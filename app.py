"""Yemek tanima + olasi alerjen API'si (FastAPI).

Uc noktalar:
  GET  /saglik  -> sunucu ayakta mi (sunumdan once uyandirmak icin)
  GET  /surum   -> model surumu ve sinif/kategori listesi
  GET  /yemekler -> katalog: tum yemekler (tarif, icerik, alerjen, kaynak, gorsel adresi)
  GET  /gorsel/{sinif} -> yemegin ornek fotografi (jpg)
  POST /analiz  -> form alani 'foto' (jpg/png). Donus: her yemek icin kutu, kategori,
                   durum (kesin / belirsiz / taninamadi), aday yemek(ler), icerik, olasi alerjenler.
Ortam degiskeni API_ANAHTARI tanimliysa istekler 'X-API-Anahtari' basligini tasimak zorundadir.

Yerelde calistirma: uvicorn app:app --host 0.0.0.0 --port 7860   (sunucu/ klasorunde)
"""
import io
import os

from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from analiz import Analizci

app = FastAPI(title="Yemek Tanıma ve Olası Alerjen API", version="1.0")
analizci = Analizci()
ANAHTAR = os.environ.get("API_ANAHTARI")
MAX_BAYT = 15 * 1024 * 1024


def _yetki(anahtar):
    if ANAHTAR and anahtar != ANAHTAR:
        raise HTTPException(status_code=401, detail="Geçersiz API anahtarı")


@app.get("/saglik")
def saglik():
    return {"durum": "ok", "cihaz": analizci.cihaz}


@app.get("/surum")
def surum(x_api_anahtari: str | None = Header(default=None)):
    _yetki(x_api_anahtari)
    c = analizci.cfg
    return {"model_surumu": c["model_surumu"], "kategoriler": c["kategoriler"],
            "siniflar": {k: v for k, v in c["siniflar"].items()}, "esikler": c["esikler"]}


@app.get("/yemekler")
def yemekler(x_api_anahtari: str | None = Header(default=None)):
    _yetki(x_api_anahtari)
    return analizci.katalog()


GORSEL = Path(__file__).parent / "gorseller"


@app.get("/gorsel/{sinif}")
def gorsel(sinif: str):
    # yalnizca bilinen sinif adlari (yol gezintisine karsi)
    if sinif not in analizci.adlar or not (GORSEL / f"{sinif}.jpg").exists():
        raise HTTPException(status_code=404, detail="Görsel yok")
    return FileResponse(GORSEL / f"{sinif}.jpg", media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.post("/analiz")
async def analiz(foto: UploadFile = File(...), x_api_anahtari: str | None = Header(default=None)):
    _yetki(x_api_anahtari)
    veri = await foto.read()
    if len(veri) > MAX_BAYT:
        raise HTTPException(status_code=413, detail="Fotoğraf 15 MB'tan büyük")
    try:
        img = Image.open(io.BytesIO(veri))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Dosya okunabilir bir fotoğraf değil")
    return analizci.analiz(img)
