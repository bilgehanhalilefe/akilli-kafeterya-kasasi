"""
ÇEKİRDEK: kamera, YOLO tespiti, tepsi güvenliği kuralları ve fiyat hesabı.
Arayüzden bağımsızdır; app.py, veri_topla.py, egit.py ve degerlendir.py bunu kullanır.

Güvenlik kuralları:
  K1 El        : Tepsi alanında el varsa fiyat hesaplanmaz ("Elinizi çekin").
                 El uzun süre çekilmezse kasiyer onayı istenir.
  K2 Kamera    : Görüntü karanlık ya da düz ve bulanıksa (lens kapatıldı) uyarı verilir.
  K3 Sabitlik  : Fiyat ancak aynı ürünler art arda birkaç karede görülünce kesinleşir.
  K4 Güven     : Skoru düşük (emin olunamayan) bir ürün varsa kasiyer onayı istenir.
  K5 Şüpheli   : SUPHELI_SINIFLAR'daki (ör. peçete) bir nesne tepsideyse kasiyer onayı istenir.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import ayarlar as A

# ------------------------------------------------------------------ DURUMLAR
BOS = "BOS"              # tepside ürün yok
OLCULUYOR = "OLCULUYOR"  # ürünler görünüyor, sabitlenmesi bekleniyor
ONAY = "ONAY"            # fiyat kesinleşti
EL = "EL"                # tepsi üstünde el var
SUPHELI = "SUPHELI"      # kasiyer onayı gerekli
KAMERA = "KAMERA"        # kamera görüşü engellendi
TEMIZ = "TEMIZ"          # (yalnızca tek kare sonucu) fiyatlanabilir

DURUM_MESAJI = {
    BOS: "Tepsi bekleniyor",
    OLCULUYOR: "Ölçülüyor, tepsiyi sabit tutun",
    ONAY: "Fiyat hesaplandı",
    EL: "Lütfen elinizi tepsiden çekin",
    SUPHELI: "Kasiyer onayı gerekli",
    KAMERA: "Kamera görüşü engellendi",
    TEMIZ: "Fiyatlanabilir",
}

DURUM_RENGI_BGR = {
    BOS: (150, 150, 150),
    OLCULUYOR: (0, 170, 230),
    ONAY: (60, 160, 60),
    EL: (40, 40, 210),
    SUPHELI: (0, 120, 240),
    KAMERA: (40, 40, 210),
    TEMIZ: (60, 160, 60),
}

UYARI_DURUMLARI = (EL, SUPHELI, KAMERA)

# best.pt yokken (hazır COCO modeliyle) sistemi deneyebilmek için
YEDEK_FIYATLAR = {
    "bowl": {"ad": "Kase (deneme)", "fiyat": 40.0},
    "cup": {"ad": "Bardak (deneme)", "fiyat": 20.0},
    "bottle": {"ad": "Şişe (deneme)", "fiyat": 15.0},
    "banana": {"ad": "Muz (deneme)", "fiyat": 10.0},
    "apple": {"ad": "Elma (deneme)", "fiyat": 10.0},
    "orange": {"ad": "Portakal (deneme)", "fiyat": 10.0},
    "sandwich": {"ad": "Sandviç (deneme)", "fiyat": 60.0},
}
YEDEK_EL_SINIFI = "person"

# ------------------------------------------------------------------ YARDIMCILAR
_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")


def ascii_yap(metin) -> str:
    """Türkçe karakterleri ASCII'ye çevirir (OpenCV yazıları ve karşılaştırma için)."""
    return str(metin).translate(_TR_ASCII)


def resim_oku(yol):
    """Türkçe karakterli yollarda da çalışan imread (Windows'ta 'Masaüstü' gibi)."""
    try:
        veri = np.fromfile(str(yol), dtype=np.uint8)
    except OSError:
        return None
    if veri.size == 0:
        return None
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def resim_yaz(yol, kare, kalite: int = 92) -> bool:
    """Türkçe karakterli yollarda da çalışan imwrite."""
    yol = Path(yol)
    uzanti = yol.suffix.lower() or ".jpg"
    parametre = [cv2.IMWRITE_JPEG_QUALITY, kalite] if uzanti in (".jpg", ".jpeg") else []
    ok, tampon = cv2.imencode(uzanti, kare, parametre)
    if ok:
        tampon.tofile(str(yol))
    return bool(ok)


def para_yaz(tutar) -> str:
    """45 -> '45 TL', 1250.5 -> '1.250,50 TL'"""
    tutar = float(tutar)
    if abs(tutar - round(tutar)) < 1e-9:
        metin = f"{int(round(tutar)):,}".replace(",", ".")
    else:
        metin = f"{tutar:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{metin} {A.PARA_BIRIMI}"


def fiyatlari_yukle(yol=None) -> dict:
    yol = Path(yol or A.FIYAT_DOSYASI)
    with open(yol, encoding="utf-8-sig") as f:  # -sig: Not Defteri'nin eklediği BOM'a dayanıklı
        veri = json.load(f)
    for sinif, bilgi in veri.items():
        if not isinstance(bilgi, dict) or "ad" not in bilgi or "fiyat" not in bilgi:
            raise ValueError(f"fiyatlar.json hatalı: '{sinif}' için 'ad' ve 'fiyat' olmalı")
        bilgi["fiyat"] = float(bilgi["fiyat"])
    return veri


# ------------------------------------------------------------------ MODEL VE TESPİT
@dataclass
class Tespit:
    sinif: str
    guven: float
    kutu: tuple  # (x1, y1, x2, y2) piksel


@dataclass
class ModelPaketi:
    model: object
    fiyatlar: dict
    el_sinifi: str
    yedek_mod: bool
    model_adi: str
    kilit: threading.Lock = field(default_factory=threading.Lock)
    kap_modeli: object = None

    @property
    def sinif_adlari(self) -> list:
        return [str(a) for a in self.model.names.values()]


def model_yukle(model_yolu=None) -> ModelPaketi:
    from ultralytics import YOLO

    yol = Path(model_yolu) if model_yolu else Path(A.MODEL_YOLU)
    if yol.exists():
        paket = ModelPaketi(YOLO(str(yol)), fiyatlari_yukle(), A.EL_SINIFI, False, yol.name)
        adlar = set(paket.sinif_adlari)
        eksik = [s for s in paket.fiyatlar if s not in adlar]
        if eksik:
            print(f"[UYARI] fiyatlar.json'daki şu sınıflar modelde yok: {eksik}")
        if A.EL_SINIFI not in adlar:
            print(f"[UYARI] Modelde '{A.EL_SINIFI}' sınıfı yok, el algılama çalışmaz!")
        bilinen = set(paket.fiyatlar) | {A.EL_SINIFI} | set(A.SUPHELI_SINIFLAR) | set(A.YOK_SAYILAN_SINIFLAR)
        fiyatsiz = sorted(adlar - bilinen)
        if fiyatsiz:
            print(f"[UYARI] Fiyatı olmayan sınıflar (görülürse kasiyer onayı istenir): {fiyatsiz}")
        if getattr(A, "KAP_KONTROL", False):
            try:
                from ultralytics import YOLOE
                km = YOLOE(A.KAP_MODELI)
                km.set_classes(A.KAP_ISTEMLERI)
                paket.kap_modeli = km
                print(f"[BİLGİ] Tanınmayan ürün kontrolü (K6) açık: {A.KAP_MODELI}")
            except Exception as e:  # model dosyası yoksa sistem yine çalışır
                print(f"[UYARI] K6 için {A.KAP_MODELI} yüklenemedi, kontrol kapalı: {e}")
    else:
        print(f"[BİLGİ] {yol} bulunamadı. Deneme için hazır model kullanılıyor: {A.YEDEK_MODEL}")
        paket = ModelPaketi(YOLO(A.YEDEK_MODEL), dict(YEDEK_FIYATLAR), YEDEK_EL_SINIFI, True, A.YEDEK_MODEL)
    return paket


def tespit_et(paket: ModelPaketi, kare_bgr) -> list:
    with paket.kilit:  # aynı modeli iki iş parçacığı aynı anda kullanmasın
        sonuc = paket.model.predict(
            kare_bgr, imgsz=A.GORUNTU_BOYUTU, conf=A.MIN_GUVEN, device=A.CIHAZ, verbose=False
        )[0]
    kutular = sonuc.boxes
    if kutular is None or len(kutular) == 0:
        return []
    adlar = sonuc.names
    xyxy = kutular.xyxy.cpu().numpy()
    guven = kutular.conf.cpu().numpy()
    sinif = kutular.cls.cpu().numpy().astype(int)
    return [
        Tespit(str(adlar[int(c)]), float(g), tuple(float(v) for v in k))
        for k, g, c in zip(xyxy, guven, sinif)
    ]


def tanimsiz_urunler(paket: ModelPaketi, kare_bgr, tespitler) -> list:
    """K6: Genel model bir kap/yiyecek görüyor ama bizim modelin hiçbir ürünü (ya da eli)
    onun içinde değilse, o nesne 'tanınmayan ürün' olarak döner."""
    if paket.kap_modeli is None:
        return []
    with paket.kilit:
        s = paket.kap_modeli.predict(kare_bgr, imgsz=A.GORUNTU_BOYUTU, conf=A.KAP_GUVEN,
                                     device=A.CIHAZ, verbose=False)[0]
    if s.boxes is None or len(s.boxes) == 0:
        return []
    merkezler = [((t.kutu[0] + t.kutu[2]) / 2, (t.kutu[1] + t.kutu[3]) / 2) for t in tespitler]
    sonuc = []
    for k, g in zip(s.boxes.xyxy.cpu().numpy(), s.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = (float(v) for v in k)
        oran = (x2 - x1) * (y2 - y1) / float(kare_bgr.shape[0] * kare_bgr.shape[1])
        if not (A.KAP_MIN_ALAN <= oran <= A.KAP_MAKS_ALAN):
            continue
        if any(x1 <= mx <= x2 and y1 <= my <= y2 for mx, my in merkezler):
            continue
        if any(iou((x1, y1, x2, y2), t.kutu) > 0.3 for t in tespitler):
            continue
        sonuc.append(Tespit(A.TANIMSIZ_SINIF, float(g), (x1, y1, x2, y2)))
    return sonuc


# ------------------------------------------------------------------ GÖRÜNTÜ KONTROLÜ (K2)
def goruntu_olc(kare_bgr) -> dict:
    kucuk = cv2.resize(kare_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    return {
        "parlaklik": float(gri.mean()),
        "std": float(gri.std()),
        "keskinlik": float(cv2.Laplacian(gri, cv2.CV_64F).var()),
    }


def goruntu_engelli_mi(olcum: dict):
    if olcum["parlaklik"] < A.KARANLIK_ESIK:
        return True, f"görüntü çok karanlık (parlaklık {olcum['parlaklik']:.0f})"
    if olcum["std"] < A.DUZ_STD_ESIK and olcum["keskinlik"] < A.BULANIK_ESIK:
        return True, "görüntü düz ve bulanık, lens kapatılmış olabilir"
    return False, ""


# ------------------------------------------------------------------ TEPSİ ALANI
def tepsi_alani(genislik, yukseklik) -> tuple:
    x1, y1, x2, y2 = A.TEPSI_ALANI
    return (x1 * genislik, y1 * yukseklik, x2 * genislik, y2 * yukseklik)


def _kesisim(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _alan(k) -> float:
    return max(1e-6, (k[2] - k[0]) * (k[3] - k[1]))


def alan_icinde_oran(kutu, alan) -> float:
    return _kesisim(kutu, alan) / _alan(kutu)


def iou(a, b) -> float:
    k = _kesisim(a, b)
    return k / (_alan(a) + _alan(b) - k)


# ------------------------------------------------------------------ TEK KARE DEĞERLENDİRME
@dataclass
class KareSonucu:
    durum: str        # BOS / TEMIZ / EL / SUPHELI / KAMERA
    urunler: Counter  # emin olunan yemekler: sınıf -> adet
    nedenler: list    # uyarı nedenleri (Türkçe)
    tespitler: list   # tüm tespitler
    etiketler: list   # her tespitin çizim türü: yemek / zayif / el / supheli / disari / diger
    olcum: dict       # parlaklık, std, keskinlik


def kare_degerlendir(tespitler, kare_boyutu, paket: ModelPaketi, olcum: dict) -> KareSonucu:
    h, w = kare_boyutu[:2]
    alan = tepsi_alani(w, h)
    engelli, neden = goruntu_engelli_mi(olcum)
    if engelli:
        return KareSonucu(KAMERA, Counter(), [neden], tespitler, ["diger"] * len(tespitler), olcum)

    urunler, nedenler, etiketler = Counter(), [], []
    el_var = False
    guclu = [t for t in tespitler if t.sinif in paket.fiyatlar and t.guven >= A.KESIN_GUVEN]
    for t in tespitler:
        if alan_icinde_oran(t.kutu, alan) < A.ALAN_ICINDE_ORAN:
            etiketler.append("disari")
        elif t.sinif == paket.el_sinifi:
            if t.guven >= A.EL_GUVEN:
                el_var = True
                etiketler.append("el")
            else:
                etiketler.append("diger")
        elif t.sinif in A.YOK_SAYILAN_SINIFLAR:
            etiketler.append("diger")
        elif t.sinif in A.SUPHELI_SINIFLAR:
            nedenler.append(f"tepside {t.sinif} var")
            etiketler.append("supheli")
        elif t.sinif == getattr(A, "TANIMSIZ_SINIF", None):
            nedenler.append("tanınmayan ürün var (sistemin bilmediği bir yemek olabilir)")
            etiketler.append("supheli")
        elif t.sinif in paket.fiyatlar:
            if t.guven >= A.KESIN_GUVEN:
                urunler[t.sinif] += 1
                etiketler.append("yemek")
            elif any(iou(t.kutu, g.kutu) > 0.6 for g in guclu):
                etiketler.append("diger")  # aynı nesne için ikinci, zayıf tahmin: yok say
            else:
                ad = paket.fiyatlar[t.sinif]["ad"]
                nedenler.append(f"emin olunamayan ürün: {ad} (%{t.guven * 100:.0f})")
                etiketler.append("zayif")
        elif paket.yedek_mod:
            etiketler.append("diger")  # hazır modelin ilgisiz sınıfları (masa, kaşık...)
        else:
            nedenler.append(f"fiyatı tanımlı olmayan sınıf: {t.sinif}")
            etiketler.append("supheli")

    if el_var:
        return KareSonucu(EL, urunler, ["tepsi üzerinde el var"], tespitler, etiketler, olcum)
    if nedenler:
        return KareSonucu(SUPHELI, urunler, nedenler, tespitler, etiketler, olcum)
    if urunler:
        return KareSonucu(TEMIZ, urunler, [], tespitler, etiketler, olcum)
    return KareSonucu(BOS, urunler, [], tespitler, etiketler, olcum)


# ------------------------------------------------------------------ FİYAT
def urun_anahtari(urunler) -> tuple:
    return tuple(sorted((str(s), int(a)) for s, a in urunler.items() if a > 0))


def fis_hesapla(urunler, fiyatlar) -> dict:
    """Fiyatı her zaman KOD hesaplar; LLM'in fişi bununla karşılaştırılır."""
    kalemler = []
    for sinif, adet in urun_anahtari(urunler):
        birim = float(fiyatlar[sinif]["fiyat"])
        kalemler.append({
            "sinif": sinif,
            "urun": fiyatlar[sinif]["ad"],
            "adet": adet,
            "birim_fiyat": birim,
            "tutar": round(adet * birim, 2),
        })
    return {
        "kalemler": kalemler,
        "toplam": round(sum(k["tutar"] for k in kalemler), 2),
        "para_birimi": A.PARA_BIRIMI,
    }


# ------------------------------------------------------------------ DURUM MAKİNESİ
@dataclass
class KasaDurumu:
    durum: str
    mesaj: str
    nedenler: list
    urunler: Counter
    fis: dict | None
    islem_no: int
    kare: KareSonucu
    ilerleme: float = 0.0   # sabitlenme ilerlemesi (0-1)
    tespit_ms: float = 0.0


class Kasa:
    """Kareden kareye çalışır: uyarıların titremesini önler, fiyatı sabit görüntüde kesinleştirir."""

    def __init__(self, paket: ModelPaketi):
        self.paket = paket
        self.islem_no = 0
        self.sifirla()

    def sifirla(self):
        self.gosterilen, self.gosterilen_nedenler = BOS, []
        self.aday, self.aday_sayac = None, 0
        self.sabit_anahtar, self.sabit_sayac = None, 0
        self.el_baslangic = None
        self.onay_anahtari, self.onay_urunler, self.fis = None, Counter(), None

    def guncelle(self, kare_bgr) -> KasaDurumu:
        olcum = goruntu_olc(kare_bgr)
        engelli, _ = goruntu_engelli_mi(olcum)
        t0 = time.perf_counter()
        tespitler = [] if engelli else tespit_et(self.paket, kare_bgr)
        if tespitler is not None and not engelli:
            tespitler = tespitler + tanimsiz_urunler(self.paket, kare_bgr, tespitler)
        ms = (time.perf_counter() - t0) * 1000
        kd = self.ilerlet(kare_degerlendir(tespitler, kare_bgr.shape, self.paket, olcum))
        kd.tespit_ms = ms
        return kd

    def ilerlet(self, ks: KareSonucu, simdi=None) -> KasaDurumu:
        simdi = time.monotonic() if simdi is None else simdi
        d = ks.durum
        if d == self.aday:
            self.aday_sayac += 1
        else:
            self.aday, self.aday_sayac = d, 1

        # K1: el görülür görülmez fiyatlama durur; uyarı EL_ONAY_KARE sonra ekrana gelir
        if d == EL:
            self.sabit_anahtar, self.sabit_sayac = None, 0
            if self.el_baslangic is None:
                self.el_baslangic = simdi
            if self.aday_sayac < A.EL_ONAY_KARE:
                return self._goster(self.gosterilen, self.gosterilen_nedenler, ks)
            if simdi - self.el_baslangic >= A.EL_KASIYER_SANIYE:
                return self._goster(SUPHELI, ["el uzun süre tepsiden çekilmedi"], ks)
            return self._goster(EL, ks.nedenler, ks)
        self.el_baslangic = None

        # K2, K4, K5 ve boş tepsi: birkaç kare üst üste görülünce ekrana gelir
        if d in (KAMERA, SUPHELI, BOS):
            self.sabit_anahtar, self.sabit_sayac = None, 0
            if self.aday_sayac >= A.DURUM_ONAY_KARE:
                if d == BOS:
                    self.onay_anahtari, self.onay_urunler, self.fis = None, Counter(), None
                return self._goster(d, ks.nedenler, ks)
            return self._goster(self.gosterilen, self.gosterilen_nedenler, ks)

        # K3: temiz kare; aynı ürünler SABIT_KARE kadar görülünce fiyat kesinleşir
        anahtar = urun_anahtari(ks.urunler)
        if anahtar == self.sabit_anahtar:
            self.sabit_sayac += 1
        else:
            self.sabit_anahtar, self.sabit_sayac = anahtar, 1
        if self.sabit_sayac >= A.SABIT_KARE:
            if anahtar != self.onay_anahtari:  # yeni işlem
                self.islem_no += 1
                self.onay_anahtari = anahtar
                self.onay_urunler = Counter(dict(anahtar))
                self.fis = fis_hesapla(self.onay_urunler, self.paket.fiyatlar)
            return self._goster(ONAY, [], ks)
        if self.gosterilen == ONAY and (anahtar == self.onay_anahtari or self.sabit_sayac < A.DURUM_ONAY_KARE):
            return self._goster(ONAY, [], ks)  # kısa titremede onaylı fiş ekranda kalır
        return self._goster(OLCULUYOR, [], ks)

    def _goster(self, durum, nedenler, ks) -> KasaDurumu:
        self.gosterilen, self.gosterilen_nedenler = durum, list(nedenler)
        onayda = durum == ONAY
        return KasaDurumu(
            durum=durum,
            mesaj=DURUM_MESAJI[durum],
            nedenler=list(nedenler),
            urunler=Counter(self.onay_urunler) if onayda else Counter(ks.urunler),
            fis=self.fis if onayda else None,
            islem_no=self.islem_no,
            kare=ks,
            ilerleme=1.0 if onayda else min(1.0, self.sabit_sayac / A.SABIT_KARE),
        )


def tek_kare_analiz(paket: ModelPaketi, kare_bgr) -> KasaDurumu:
    """Fotoğraf modu ve değerlendirme için: tek görüntüden karar verir (sabitlik beklenmez)."""
    olcum = goruntu_olc(kare_bgr)
    engelli, _ = goruntu_engelli_mi(olcum)
    t0 = time.perf_counter()
    tespitler = [] if engelli else tespit_et(paket, kare_bgr)
    if not engelli:
        tespitler = tespitler + tanimsiz_urunler(paket, kare_bgr, tespitler)
    ms = (time.perf_counter() - t0) * 1000
    ks = kare_degerlendir(tespitler, kare_bgr.shape, paket, olcum)
    if ks.durum == TEMIZ:
        durum, fis = ONAY, fis_hesapla(ks.urunler, paket.fiyatlar)
    else:
        durum, fis = ks.durum, None
    return KasaDurumu(durum, DURUM_MESAJI[durum], list(ks.nedenler), Counter(ks.urunler), fis, 0, ks, 1.0, ms)


# ------------------------------------------------------------------ ÇİZİM
_CIZIM_RENGI = {
    "yemek": (60, 160, 60),
    "zayif": (0, 165, 255),
    "el": (40, 40, 230),
    "supheli": (0, 120, 240),
    "disari": (120, 120, 120),
    "diger": (170, 170, 170),
}


def ciz(kare_bgr, kd: KasaDurumu) -> np.ndarray:
    img = kare_bgr.copy()
    h, w = img.shape[:2]
    kalin = max(2, round(w / 640))
    yazi = max(0.5, w / 1600)
    renk = DURUM_RENGI_BGR.get(kd.durum, (200, 200, 200))
    x1, y1, x2, y2 = (int(v) for v in tepsi_alani(w, h))
    cv2.rectangle(img, (x1, y1), (x2, y2), renk, kalin + 1)
    for t, tur in zip(kd.kare.tespitler, kd.kare.etiketler):
        c = _CIZIM_RENGI.get(tur, (170, 170, 170))
        a, b, e, f = (int(v) for v in t.kutu)
        cv2.rectangle(img, (a, b), (e, f), c, kalin)
        etiket = f"{ascii_yap(t.sinif)} {t.guven:.2f}"
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi, 1)
        ust = max(th + 8, b)
        cv2.rectangle(img, (a, ust - th - 8), (a + tw + 6, ust), c, -1)
        cv2.putText(img, etiket, (a + 3, ust - 5), cv2.FONT_HERSHEY_SIMPLEX, yazi, (255, 255, 255), 1, cv2.LINE_AA)
    serit = int(44 * yazi / 0.8)
    cv2.rectangle(img, (0, 0), (w, serit), renk, -1)
    baslik = ascii_yap(kd.mesaj).upper()
    if kd.durum == OLCULUYOR:
        baslik += f"  %{int(kd.ilerleme * 100)}"
    if kd.durum == ONAY and kd.fis:
        baslik += f"   TOPLAM: {ascii_yap(para_yaz(kd.fis['toplam']))}"
    cv2.putText(img, baslik, (12, int(serit * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, yazi * 1.15,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------ KAMERA
def _arka_uc():
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW  # Windows: hızlı açılır, ayar penceresi (S tuşu) çalışır
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def _sayi_mi(kaynak) -> bool:
    return isinstance(kaynak, int) or (isinstance(kaynak, str) and kaynak.strip().isdigit())


def kamera_ac(kaynak=None):
    kaynak = A.KAMERA_KAYNAK if kaynak is None else kaynak
    if not _sayi_mi(kaynak):
        cap = cv2.VideoCapture(str(kaynak))
        if not cap.isOpened():
            raise RuntimeError(f"Video dosyası açılamadı: {kaynak}")
        return cap
    kaynak = int(kaynak)
    cap = cv2.VideoCapture(kaynak, _arka_uc())
    if not cap.isOpened() and kaynak != 0:
        print(f"[UYARI] {kaynak} numaralı kamera açılamadı, 0 numara deneniyor.")
        cap = cv2.VideoCapture(0, _arka_uc())
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı. Kablo takılı mı? 'python veri_topla.py --liste' ile numarayı kontrol et.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, A.KAMERA_GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, A.KAMERA_YUKSEKLIK)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if A.OTOFOKUS_KAPAT:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if A.KAMERA_ODAK is not None:
        cap.set(cv2.CAP_PROP_FOCUS, A.KAMERA_ODAK)
    if A.KAMERA_POZLAMA is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, A.KAMERA_POZLAMA)
    return cap


class KameraOkuyucu:
    """Kameradan sürekli okur ve en son kareyi tutar (gecikmeyi önler).
    Kaynak bir video dosyasıysa kendi hızında ve döngü halinde oynatır (yedek demo için)."""

    def __init__(self, kaynak=None):
        self.kaynak = A.KAMERA_KAYNAK if kaynak is None else kaynak
        self.cap = kamera_ac(self.kaynak)
        self.dosya_mi = not _sayi_mi(self.kaynak)
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.dosya_mi else 0
        self.bekleme = (1.0 / fps if fps and fps > 0 else 1 / 25) if self.dosya_mi else 0.0
        self._kare, self._sayac = None, 0
        self._kilit = threading.Lock()
        self._calisiyor = False
        self.hata = None

    def baslat(self):
        self._calisiyor = True
        threading.Thread(target=self._dongu, daemon=True).start()
        return self

    def _dongu(self):
        basarisiz = 0
        while self._calisiyor:
            ok, kare = self.cap.read()
            if not ok and self.dosya_mi:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # video bitti: başa sar
                ok, kare = self.cap.read()
            if not ok:
                basarisiz += 1
                if basarisiz > 40:
                    self.hata = "Kameradan görüntü alınamıyor (kablo çıktı mı?)"
                time.sleep(0.05)
                continue
            basarisiz, self.hata = 0, None
            with self._kilit:
                self._kare, self._sayac = kare, self._sayac + 1
            if self.bekleme:
                time.sleep(self.bekleme)

    def son_kare(self):
        with self._kilit:
            return (None if self._kare is None else self._kare.copy()), self._sayac

    def durdur(self):
        self._calisiyor = False
        time.sleep(0.1)
        self.cap.release()


# ------------------------------------------------------------------ KAYIT
class Kayitci:
    """Her olayı kayitlar/islemler.csv dosyasına yazar ve görüntüsünü saklar (rapor ve denetim için).
    CSV, Türkçe Excel'de doğru açılsın diye ';' ile ayrılır ve UTF-8 BOM ile yazılır."""

    BASLIKLAR = ["zaman", "olay", "islem_no", "durum", "urunler", "toplam",
                 "nedenler", "llm_dogrulama", "llm_sure_sn", "tespit_ms", "goruntu"]

    def __init__(self, klasor=None):
        self.klasor = Path(klasor or A.KAYIT_KLASORU)
        (self.klasor / "goruntuler").mkdir(parents=True, exist_ok=True)
        self.csv_yolu = self.klasor / "islemler.csv"
        self._kilit = threading.Lock()
        if not self.csv_yolu.exists():
            with open(self.csv_yolu, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f, delimiter=";").writerow(self.BASLIKLAR)

    def yaz(self, olay, kd: KasaDurumu | None = None, kare_bgr=None, llm: dict | None = None):
        zaman = datetime.now()
        goruntu = ""
        if kare_bgr is not None:
            goruntu = f"{zaman:%Y%m%d_%H%M%S_%f}_{olay}.jpg"
            resim_yaz(self.klasor / "goruntuler" / goruntu, kare_bgr, 85)
        llm = llm or {}
        satir = [
            zaman.isoformat(timespec="seconds"),
            olay,
            kd.islem_no if kd else "",
            kd.durum if kd else "",
            json.dumps(dict(kd.urunler), ensure_ascii=False) if kd else "",
            kd.fis["toplam"] if kd and kd.fis else "",
            " | ".join(kd.nedenler) if kd else "",
            llm.get("dogrulama", ""),
            llm.get("sure_sn", ""),
            f"{kd.tespit_ms:.0f}" if kd else "",
            goruntu,
        ]
        with self._kilit, open(self.csv_yolu, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow(satir)


# ------------------------------------------------------------------ VERİ SETİ (Roboflow dışa aktarımı)
def veri_yaml_hazirla(yaml_yolu) -> Path:
    """Roboflow'un data.yaml dosyasını mutlak yollara çevirir (Windows'ta yol hatalarını önler)."""
    import yaml

    yaml_yolu = Path(yaml_yolu).resolve()
    if yaml_yolu.is_dir():
        yaml_yolu = yaml_yolu / "data.yaml"
    kok = yaml_yolu.parent
    with open(yaml_yolu, encoding="utf-8") as f:
        veri = yaml.safe_load(f)
    yeni = {"path": str(kok), "names": veri["names"]}
    for anahtar, adaylar in (("train", ["train"]), ("val", ["valid", "val"]), ("test", ["test"])):
        for k in adaylar:
            if (kok / k / "images").is_dir():
                yeni[anahtar] = f"{k}/images"
                break
    if "train" not in yeni:
        raise FileNotFoundError(f"{kok} içinde train/images klasörü yok. Roboflow'dan 'YOLOv8' biçiminde indir.")
    yeni.setdefault("val", yeni.get("test", yeni["train"]))
    hedef = kok / "data_kasa.yaml"
    with open(hedef, "w", encoding="utf-8") as f:
        yaml.safe_dump(yeni, f, allow_unicode=True, sort_keys=False)
    return hedef


def sinif_adlari_oku(yaml_yolu) -> list:
    import yaml

    yaml_yolu = Path(yaml_yolu)
    if yaml_yolu.is_dir():
        yaml_yolu = yaml_yolu / "data.yaml"
    with open(yaml_yolu, encoding="utf-8") as f:
        adlar = yaml.safe_load(f)["names"]
    if isinstance(adlar, dict):
        return [str(adlar[k]) for k in sorted(adlar)]
    return [str(a) for a in adlar]
