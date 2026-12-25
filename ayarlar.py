"""
AKILLI KAFETERYA KASASI - AYARLAR
Değiştirmen gereken neredeyse her şey bu dosyada.
"""
import sys
from pathlib import Path

KLASOR = Path(__file__).resolve().parent

# Windows'ta çıktı bir dosyaya yönlendirilirse emoji yüzünden program çökmesin
for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

# ------------------------------------------------------------------ MODEL
# Eğittiğin modeli (best.pt) "modeller" klasörüne koy. egit.py bunu otomatik yapar.
MODEL_YOLU = KLASOR / "modeller" / "best.pt"
# best.pt yoksa sistemin çalıştığını görmek için hazır COCO modeli kullanılır.
# (İlk çalıştırmada internetten iner; demodan önce bir kez internet varken çalıştır.)
YEDEK_MODEL = "yolo26n.pt"
GORUNTU_BOYUTU = 640      # YOLO'ya verilen görüntü boyutu
CIHAZ = None              # None: otomatik (NVIDIA varsa GPU). İstersen "cpu" ya da 0 yaz.

# ------------------------------------------------------------------ SINIFLAR
# Roboflow'da etiketlerken BİREBİR bu adları kullan (Türkçe karakter YOK).
# Yemek sınıfları ve fiyatları fiyatlar.json dosyasında.
EL_SINIFI = "el"
SUPHELI_SINIFLAR = ["pecete"]     # tepsi alanında görülürse kasiyer onayı istenir
YOK_SAYILAN_SINIFLAR = ["tepsi"]  # bunlar ne fiyatlanır ne de uyarı verir

# ------------------------------------------------------------------ EŞİKLER
MIN_GUVEN = 0.25          # bunun altındaki tespitler tamamen yok sayılır

# K6 - Tanınmayan ürün: metinle sorulan genel model (YOLOE) tepside bir tabak/kase/yiyecek
# görür ama bizim model orada hiçbir ürün bulamazsa (örn. hiç görülmemiş bir yemek) fiyat verilmez.
KAP_KONTROL = True
KAP_MODELI = "yoloe-26l-seg.pt"
KAP_ISTEMLERI = ["plate", "bowl", "food", "pastry"]
KAP_GUVEN = 0.25
KAP_MAKS_ALAN = 0.20      # karenin %20'sinden büyük kutu = tepsinin kendisi, yok say
KAP_MIN_ALAN = 0.01
TANIMSIZ_SINIF = "tanimsiz_urun"
KESIN_GUVEN = 0.50        # yemek skoru bunun altındaysa "emin değilim" -> kasiyer onayı
EL_GUVEN = 0.30           # el eşiği düşük tutulur: eli kaçırmaktansa yanlış alarm iyidir
TEPSI_ALANI = (0.03, 0.03, 0.97, 0.97)  # görüntünün oranı olarak (x1, y1, x2, y2)
ALAN_ICINDE_ORAN = 0.30   # kutunun en az bu kadarı tepsi alanındaysa "tepside" sayılır

SABIT_KARE = 8            # aynı ürünler bu kadar ardışık karede görülünce fiyat kesinleşir
DURUM_ONAY_KARE = 3       # uyarılar titremesin diye bu kadar kare üst üste görülmeli
EL_ONAY_KARE = 2          # el uyarısı için gereken ardışık kare (güvenlik için düşük)
EL_KASIYER_SANIYE = 5.0   # el bu kadar saniyeden uzun kalırsa kasiyer onayı istenir

# Kamera kapatma tespiti (değerler arayüzde "Sistem" kutusunda görünür, ona göre ayarla)
KARANLIK_ESIK = 40        # ortalama parlaklık (0-255) bunun altındaysa
DUZ_STD_ESIK = 12         # parlaklığın std sapması bunun altında VE
BULANIK_ESIK = 8          # keskinlik (Laplacian varyansı) bunun altındaysa -> lens kapalı

# ------------------------------------------------------------------ KAMERA
KAMERA_KAYNAK = 1         # 0: laptopun kendi kamerası, 1: USB kamera (C920). Video da olur: "demo.mp4"
KAMERA_GENISLIK = 1280
KAMERA_YUKSEKLIK = 720
OTOFOKUS_KAPAT = True
KAMERA_ODAK = None        # veri_topla.py ekranındaki "odak" değerini yaz (ör. 30). None: dokunma
KAMERA_POZLAMA = None     # ör. -6 (Windows). None: otomatik pozlama

# ------------------------------------------------------------------ LLM (OLLAMA)
LLM_ACIK = True
LLM_MODEL = "qwen3.5:2b"  # daha iyi Türkçe için "qwen3.5:4b" deneyebilirsin
LLM_ADRES = "http://127.0.0.1:11434"
LLM_ZAMAN_ASIMI = 120     # saniye
PARA_BIRIMI = "TL"

# ------------------------------------------------------------------ DOSYALAR
FIYAT_DOSYASI = KLASOR / "fiyatlar.json"
KAYIT_KLASORU = KLASOR / "kayitlar"
EKRAN_GENISLIK = 960      # arayüzde gösterilen görüntünün genişliği
