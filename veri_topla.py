"""
VERİ TOPLAMA ARACI (kendi kameranla, kendi standında)

  python veri_topla.py --liste                 bağlı kameraları listeler
  python veri_topla.py --oturum egitim         fotoğrafları veri/egitim/ klasörüne kaydeder
  python veri_topla.py --oturum test           test çekimi (AYRI bir günde / saatte yap)

Tuşlar:
  BOŞLUK : fotoğraf kaydet
  A      : otomatik çekim aç/kapa (--aralik saniyede bir kaydeder; arada tepsiyi değiştir!)
  1-7    : senaryo seç (dosya adının başına yazılır, değerlendirme bunu kullanır)
  S      : kamera ayar penceresi (Windows: otofokus / pozlama / odak elle ayarlanır)
  Q, ESC : çıkış
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import cv2

import ayarlar as A
import cekirdek as C

SENARYOLAR = {
    ord("1"): "normal",         # yemekler açık, el yok
    ord("2"): "el_tam",         # bir yemeğin üstü elle tamamen kapalı
    ord("3"): "el_kismi",       # bir yemeğin üstü elle kısmen kapalı
    ord("4"): "el_kenar",       # el tepsinin kenarında / tepsiyi tutuyor
    ord("5"): "bos",            # boş tepsi
    ord("6"): "kamera_kapali",  # lens elle kapatılmış (etiketlemeye gerek yok)
    ord("7"): "pecete",         # bir yemeğin üstünde peçete
}


def kameralari_listele():
    print("Kameralar aranıyor...")
    bulundu = False
    try:  # olmayan kamera numaraları için OpenCV'nin uyarı yağmurunu sustur
        eski = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        eski = None
    for i in range(6):
        cap = cv2.VideoCapture(i, C._arka_uc())
        if cap.isOpened():
            ok, kare = cap.read()
            boyut = f"{kare.shape[1]}x{kare.shape[0]}" if ok else "görüntü alınamadı"
            print(f"  {i} numaralı kamera: {boyut}")
            bulundu = True
        cap.release()
    if eski is not None:
        cv2.utils.logging.setLogLevel(eski)
    if not bulundu:
        print("  Hiç kamera bulunamadı.")
    print("ayarlar.py içindeki KAMERA_KAYNAK değerini USB kameranın numarasına ayarla (genelde 1).")


def yaz(img, metin, satir, renk=(255, 255, 255)):
    y = 30 + satir * 30
    cv2.putText(img, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, renk, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Veri toplama aracı")
    ap.add_argument("--oturum", default=datetime.now().strftime("oturum_%Y%m%d_%H%M"))
    ap.add_argument("--kamera", default=None, help="kamera numarası (varsayılan: ayarlar.py)")
    ap.add_argument("--aralik", type=float, default=1.0, help="otomatik çekim aralığı (sn)")
    ap.add_argument("--liste", action="store_true", help="bağlı kameraları listele")
    a = ap.parse_args()
    if a.liste:
        kameralari_listele()
        return

    klasor = A.KLASOR / "veri" / a.oturum
    klasor.mkdir(parents=True, exist_ok=True)
    cap = C.kamera_ac(a.kamera)
    senaryo, oto, son_oto, flas = "normal", False, 0.0, 0
    kayit_sayisi = len(list(klasor.glob("*.jpg")))
    print(f"Kayıt klasörü: {klasor}")
    pencere = "Veri Toplama (Q: cikis)"
    zamanlar = []
    ayar_yazi, son_ayar = "", 0.0
    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kameradan görüntü alınamadı.")
            time.sleep(0.2)
            continue
        zamanlar = (zamanlar + [time.time()])[-30:]
        fps = (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0
        goster = kare.copy()
        h, w = goster.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in C.tepsi_alani(w, h))
        cv2.rectangle(goster, (x1, y1), (x2, y2), (0, 255, 255), 2)
        olc = C.goruntu_olc(kare)
        engelli, _ = C.goruntu_engelli_mi(olc)
        yaz(goster, f"Oturum: {a.oturum}   Senaryo: {senaryo}   Kayit: {kayit_sayisi}   FPS: {fps:.0f}", 0, (0, 255, 255))
        yaz(goster, f"BOSLUK kaydet | A otomatik ({'ACIK' if oto else 'kapali'}) | 1-7 senaryo | S ayarlar | Q cikis", 1)
        yaz(goster, "1 normal  2 el_tam  3 el_kismi  4 el_kenar  5 bos  6 kamera_kapali  7 pecete", 2)
        if time.time() - son_ayar > 5:  # kamera ayarını sık sormak bazı kameraları dondurur
            ayar_yazi = f"odak={cap.get(cv2.CAP_PROP_FOCUS):.0f}  pozlama={cap.get(cv2.CAP_PROP_EXPOSURE):.1f}"
            son_ayar = time.time()
        yaz(goster, f"{ayar_yazi}  "
                    f"parlaklik={olc['parlaklik']:.0f}  std={olc['std']:.0f}  keskinlik={olc['keskinlik']:.0f}"
                    f"{'  -> KAMERA KAPALI SAYILIR' if engelli else ''}", 3, (180, 255, 180))
        if flas > 0:
            cv2.rectangle(goster, (0, 0), (w - 1, h - 1), (255, 255, 255), 12)
            flas -= 1
        cv2.imshow(pencere, goster if w <= 1280 else cv2.resize(goster, (1280, int(h * 1280 / w))))
        tus = cv2.waitKey(1) & 0xFF
        if tus == 32 or (oto and time.time() - son_oto >= a.aralik):
            ad = f"{senaryo}__{a.oturum}__{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            if C.resim_yaz(klasor / ad, kare):
                kayit_sayisi += 1
                flas = 3
            son_oto = time.time()
        elif tus in SENARYOLAR:
            senaryo = SENARYOLAR[tus]
        elif tus in (ord("a"), ord("A")):
            oto, son_oto = not oto, time.time()
        elif tus in (ord("s"), ord("S")):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)  # Windows'ta sürücünün ayar penceresini açar
        elif tus in (ord("q"), ord("Q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{kayit_sayisi} fotoğraf: {klasor}")


if __name__ == "__main__":
    main()
