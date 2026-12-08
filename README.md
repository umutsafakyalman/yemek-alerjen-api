# Yemek Tanıma ve Olası Alerjen API

Yemekhane tepsisi fotoğrafındaki yemekleri bulur (YOLO11s, ONNX), üst kategori ve yemek sınıfını belirler,
yemeği reçete veritabanıyla eşleştirip içerik ve **olası** alerjen bilgisini döner.
Alerjen bilgisi görüntüden değil, internetteki reçetelerden türetilmiştir; "alerjen içermez" güvencesi vermez.

| Uç nokta | Ne yapar |
|---|---|
| `GET /saglik` | Sunucu ayakta mı |
| `GET /surum` | Model sürümü, sınıflar, eşikler |
| `GET /yemekler` | Katalog: tarif, içerik, alerjen, kaynak |
| `GET /gorsel/{sinif}` | Yemeğin örnek fotoğrafı |
| `POST /analiz` | Form alanı `foto` → her yemek için kutu, kategori, kesin / belirsiz / tanınamadı, olası alerjenler |

Render'da: `render.yaml` (Blueprint). Yerelde: `pip install -r requirements.txt` ve `uvicorn app:app --port 7860`.
