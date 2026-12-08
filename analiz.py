"""Tepsi fotografini analiz eder: YOLO kutulari + her kutu icin TUM siniflarin olasiliklari.

Ultralytics'in hazir predict() cikti her kutu icin yalnizca tek sinif verir. Burada modelin ham
ciktisini (1, 4+nc, N) kendimiz isleriz; boylece her kutu icin butun sinif skorlari elde kalir ve
  - en yuksek skor esigin altindaysa / 'diger' ise  -> "taninamadi" (varsa ust kategoriyle)
  - ilk iki aday birbirine yakinsa                   -> "belirsiz" (iki aday birlikte)
  - aksi halde                                       -> "kesin"
kararlari verilebilir. Esikler siniflar.json'dadir (kod degismeden ayarlanir).

Iki motor:
  - torch : model/best.pt (yerel GPU sunucusu). torch + ultralytics gerekir.
  - onnx  : model/best.onnx (bulut, ornegin Render). Sadece onnxruntime + numpy + opencv gerekir, ~150 MB bellek.
MOTOR ortam degiskeni (torch / onnx) ile secilir; verilmezse best.pt ve torch varsa torch, yoksa onnx.
Iki motor ayni on isleme (letterbox 640, RGB), ayni ham cikti (1, 4+nc, N) ve ayni sinif bagimsiz NMS'i kullanir.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

KOK = Path(__file__).parent


def _motor_sec():
    m = os.environ.get("MOTOR")
    if m:
        return m
    try:
        import torch  # noqa: F401
        if (KOK / "model" / "best.pt").exists():
            return "torch"
    except ImportError:
        pass
    return "onnx"


def _letterbox(rgb, boyut):
    """Ultralytics LetterBox(auto=False, center=True) ile ayni: oranli kucult, 114 grisiyle ortala."""
    import cv2
    h, w = rgb.shape[:2]
    oran = min(boyut / h, boyut / w)
    yw, yh = int(round(w * oran)), int(round(h * oran))
    dw, dh = (boyut - yw) / 2, (boyut - yh) / 2
    if (w, h) != (yw, yh):
        rgb = cv2.resize(rgb, (yw, yh), interpolation=cv2.INTER_LINEAR)
    ust, alt = int(round(dh - 0.1)), int(round(dh + 0.1))
    sol, sag = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(rgb, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def _nms(xyxy, skor, esik):
    """torchvision.ops.nms ile ayni: skora gore sirala, IoU > esik olanlari at."""
    x1, y1, x2, y2 = xyxy.T
    alan = (x2 - x1) * (y2 - y1)
    sira = np.argsort(-skor, kind="stable")
    tut = []
    while sira.size:
        i = sira[0]; tut.append(i)
        xx1 = np.maximum(x1[i], x1[sira[1:]]); yy1 = np.maximum(y1[i], y1[sira[1:]])
        xx2 = np.minimum(x2[i], x2[sira[1:]]); yy2 = np.minimum(y2[i], y2[sira[1:]])
        kes = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kes / (alan[i] + alan[sira[1:]] - kes)
        sira = sira[1:][iou <= esik]
    return np.array(tut, dtype=int)


class Analizci:
    def __init__(self, model_yolu=KOK / "model" / "best.pt", siniflar=KOK / "siniflar.json",
                 receteler=KOK / "receteler.json", cihaz=None):
        self.cfg = json.loads(Path(siniflar).read_text(encoding="utf-8"))
        self.db = json.loads(Path(receteler).read_text(encoding="utf-8"))
        self.motor = _motor_sec()
        if self.motor == "torch":
            import torch
            from ultralytics import YOLO
            # CIHAZ ortam degiskeni ile zorlanabilir (orn. CIHAZ=cpu)
            self.cihaz = cihaz or os.environ.get("CIHAZ") or ("cuda" if torch.cuda.is_available() else "cpu")
            yolo = YOLO(str(model_yolu))
            self.model = yolo.model.to(self.cihaz).float().eval()
            self.adlar = [yolo.names[i] for i in range(len(yolo.names))]
            self.stride = int(self.model.stride.max())
        else:
            import ast
            import onnxruntime as ort
            secenek = ort.SessionOptions()
            secenek.intra_op_num_threads = int(os.environ.get("ONNX_IS_PARCACIGI", "0"))  # 0 = otomatik
            self.oturum = ort.InferenceSession(str(Path(model_yolu).with_suffix(".onnx")), secenek,
                                               providers=["CPUExecutionProvider"])
            self.cihaz = "cpu-onnx"
            adlar = ast.literal_eval(self.oturum.get_modelmeta().custom_metadata_map["names"])
            self.adlar = [adlar[i] for i in range(len(adlar))]
        eksik = [a for a in self.adlar if a not in self.cfg["siniflar"]]
        if eksik:
            raise ValueError(f"siniflar.json'da tanimsiz model siniflari: {eksik}")
        self.e = self.cfg["esikler"]

    # ---------------- model ----------------
    def _tahmin(self, img):
        """img: RGB PIL. Donus: [(xyxy, skorlar[nc])] orijinal goruntu koordinatlarinda."""
        if self.motor == "onnx":
            return self._tahmin_onnx(img)
        import torch
        with torch.no_grad():
            return self._tahmin_torch(img)

    def _tahmin_onnx(self, img):
        rgb = np.asarray(img)
        boyut = self.cfg.get("imgsz", 640)
        x = _letterbox(rgb, boyut)
        t = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        y = self.oturum.run(None, {self.oturum.get_inputs()[0].name: t})[0][0].T   # (N, 4+nc)
        kutu, skor = y[:, :4], y[:, 4:]
        enb = skor.max(1)
        m = enb >= self.e["kutu_esik"]
        kutu, skor, enb = kutu[m], skor[m], enb[m]
        if not len(kutu):
            return []
        xyxy = np.empty_like(kutu)
        xyxy[:, 0] = kutu[:, 0] - kutu[:, 2] / 2; xyxy[:, 1] = kutu[:, 1] - kutu[:, 3] / 2
        xyxy[:, 2] = kutu[:, 0] + kutu[:, 2] / 2; xyxy[:, 3] = kutu[:, 1] + kutu[:, 3] / 2
        keep = _nms(xyxy, enb, self.e["nms_iou"])[: self.e.get("max_kutu", 30)]
        xyxy = xyxy[keep].copy()
        # ultralytics ops.scale_boxes ile ayni
        h0, w0 = rgb.shape[:2]
        kazanc = min(boyut / h0, boyut / w0)
        px, py = round((boyut - w0 * kazanc) / 2 - 0.1), round((boyut - h0 * kazanc) / 2 - 0.1)
        xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - px) / kazanc).clip(0, w0)
        xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - py) / kazanc).clip(0, h0)
        return list(zip(xyxy.astype(float).tolist(), skor[keep]))

    def _tahmin_torch(self, img):
        import torch
        import torchvision
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import ops
        rgb = np.asarray(img)
        lb = LetterBox(new_shape=(self.cfg.get("imgsz", 640),) * 2, auto=False, stride=self.stride)
        x = lb(image=rgb)
        t = torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255).to(self.cihaz)
        y = self.model(t)
        y = y[0] if isinstance(y, (list, tuple)) else y          # (1, 4+nc, N)
        y = y[0].T                                                # (N, 4+nc)
        kutu, skor = y[:, :4], y[:, 4:]
        enb = skor.max(1).values
        m = enb >= self.e["kutu_esik"]
        kutu, skor, enb = kutu[m], skor[m], enb[m]
        if not len(kutu):
            return []
        xyxy = ops.xywh2xyxy(kutu)
        # sinif bagimsiz NMS: ayni tabaga iki farkli etiketli kutu cizilmesin
        keep = torchvision.ops.nms(xyxy, enb, self.e["nms_iou"])[: self.e.get("max_kutu", 30)]
        xyxy = ops.scale_boxes(t.shape[2:], xyxy[keep].clone(), rgb.shape[:2])
        return list(zip(xyxy.cpu().tolist(), skor[keep].cpu().numpy()))

    # ---------------- karar ----------------
    def _sinif(self, ad):
        return self.cfg["siniflar"][ad]

    def _kategori(self, skorlar):
        """Her ust kategori icin, o kategorideki siniflarin en yuksek skoru."""
        k = {}
        for i, s in enumerate(skorlar):
            kat = self._sinif(self.adlar[i]).get("kategori")
            if kat:
                k[kat] = max(k.get(kat, 0.0), float(s))
        if not k:
            return None, 0.0
        kat = max(k, key=k.get)
        return kat, k[kat]

    def _yemek_bilgisi(self, ad, olasilik):
        s = self._sinif(ad)
        kayit = self.db["yemekler"].get(ad, {})
        icerik = kayit.get("icerik", [])
        return {"sinif": ad, "yemek": s["ad"], "kategori": s.get("kategori"),
                "olasilik": round(float(olasilik), 3), "icerik": icerik,
                "alerjenler": self.alerjenler(ad),
                # kaynaklar arasinda farkli olan (bazi tariflerde gecen) alerjenler
                "olasi_alerjenler": [self.db["alerjen_gruplari"].get(k, k) for k in kayit.get("olasi_alerjenler", [])],
                "kaynaklar": kayit.get("kaynaklar", []),
                "aciklama": kayit.get("aciklama", ""),
                "hazirlanis": kayit.get("hazirlanis", []),
                "notlar": kayit.get("notlar", ""),
                "gorsel": f"/gorsel/{ad}" if (KOK / "gorseller" / f"{ad}.jpg").exists() else None}

    def katalog(self):
        """Uygulamadaki yemek katalogu: modelin tanidigi tum yemekler, kategori sirasiyla."""
        sira = {k: i for i, k in enumerate(self.cfg["kategoriler"])}
        out = [self._yemek_bilgisi(a, 1.0) for a in self.adlar if not self._sinif(a).get("diger")]
        for y in out:
            y.pop("olasilik")
        out.sort(key=lambda y: sira.get(y["kategori"], 99))
        return {"model_surumu": self.cfg["model_surumu"], "kategoriler": self.cfg["kategoriler"],
                "yemekler": out, "uyari": self.db["uyari"],
                "alerjen_listesi_kaynagi": self.db.get("alerjen_listesi_kaynagi")}

    def alerjenler(self, ad):
        """Alerjenler goruntuden degil, recete icerigi -> malzeme_alerjen tablosundan turetilir."""
        kayit = self.db["yemekler"].get(ad, {})
        tablo = self.db["malzeme_alerjen"]
        grup = self.db["alerjen_gruplari"]
        out = []
        for malz in kayit.get("icerik", []):
            for a in tablo.get(malz.lower(), []):
                if grup[a] not in out:
                    out.append(grup[a])
        return out

    def _karar(self, skorlar):
        e = self.e
        sira = np.argsort(-skorlar)
        i1, i2 = int(sira[0]), int(sira[1]) if len(sira) > 1 else None
        a1, s1 = self.adlar[i1], float(skorlar[i1])
        kat, kat_skor = self._kategori(skorlar)
        kategori = kat if kat_skor >= e["kategori_esik"] else None

        if self._sinif(a1).get("diger") or s1 < e["tanima_esik"]:
            return {"durum": "taninamadi", "kategori": kategori, "adaylar": [],
                    "mesaj": f"{kategori or 'Yemek'} - yemek tanınamadı. Alerjen bilgisi için "
                             f"yemekhane personeline danışınız."}
        adaylar = [self._yemek_bilgisi(a1, s1)]
        if i2 is not None:
            a2, s2 = self.adlar[i2], float(skorlar[i2])
            if (not self._sinif(a2).get("diger") and s2 >= e["aday_min"]
                    and s2 / max(s1, 1e-9) >= e["belirsiz_oran"]):
                adaylar.append(self._yemek_bilgisi(a2, s2))
                return {"durum": "belirsiz", "kategori": kategori or adaylar[0]["kategori"],
                        "adaylar": adaylar,
                        "mesaj": f"Kesin değil: {adaylar[0]['yemek']} veya {adaylar[1]['yemek']} olabilir. "
                                 f"İki yemeğin olası alerjenleri birlikte gösterilmiştir."}
        return {"durum": "kesin", "kategori": adaylar[0]["kategori"], "adaylar": adaylar,
                "mesaj": adaylar[0]["yemek"]}

    # ---------------- disari acik ----------------
    def analiz(self, img):
        t0 = time.time()
        img = ImageOps.exif_transpose(img).convert("RGB")
        en = self.cfg.get("max_kenar", 1600)          # cok buyuk telefon fotograflarini kucult
        if max(img.size) > en:
            img.thumbnail((en, en))
        yemekler = []
        for kutu, skor in self._tahmin(img):
            k = self._karar(skor)
            k["kutu"] = [round(v, 1) for v in kutu]
            k["skor"] = round(float(skor.max()), 3)
            yemekler.append(k)
        yemekler.sort(key=lambda y: (y["kutu"][1], y["kutu"][0]))
        return {"model_surumu": self.cfg["model_surumu"], "genislik": img.width, "yukseklik": img.height,
                "sure_ms": round((time.time() - t0) * 1000), "yemekler": yemekler,
                "uyari": self.db["uyari"]}
