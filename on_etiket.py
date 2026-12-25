"""
Otomatik ön etiketleme.
veri/egitim ve veri/deneme içindeki fotoğraflara yapay zekâ (YOLOE, metinle sorulan model)
ile kutu çizer, Roboflow'a yüklenecek YOLO formatında etiket_on.zip hazırlar.
Kullanıcı Roboflow'da sadece yanlışları düzeltir.
"""
import os
import sys
import shutil
import zipfile
import traceback
from pathlib import Path

import ayarlar  # konsol Türkçe karakter ayarı için  # noqa: F401
import cv2

KOK = Path(__file__).resolve().parent
KAYNAKLAR = [KOK / "veri" / "egitim", KOK / "veri" / "deneme"]
CIKTI = KOK / "etiket_on"

SINIFLAR = ["corba", "ana_yemek", "pilav_makarna", "yan_urun", "ekmek", "icecek", "el"]
# Her sınıf için modele sorulacak İngilizce ifadeler
ISTEMLER = {
    "corba": ["bowl of soup", "soup"],
    "ana_yemek": ["meat dish", "chicken", "meatballs", "stew", "grilled meat", "fried chicken",
                  "vegetable dish", "kebab"],
    "pilav_makarna": ["rice", "rice pilaf", "bulgur", "pasta", "macaroni", "spaghetti"],
    "yan_urun": ["salad", "yogurt", "dessert", "cake", "pudding", "small bowl of yogurt"],
    "ekmek": ["bread", "piece of bread", "bread roll"],
    "icecek": ["plastic water bottle", "water bottle", "plastic bottle", "bottle", "ayran cup"],
    "el": ["human hand", "hand", "arm", "person's hand", "fingers"],
}
ADAYLAR = ["yoloe-26l-seg.pt", "yoloe-26s-seg.pt", "yoloe-11l-seg.pt",
           "yoloe-11s-seg.pt", "yolov8l-worldv2.pt", "yolov8s-worldv2.pt"]
RENKLER = {"corba": (0, 140, 255), "ana_yemek": (180, 0, 180), "pilav_makarna": (0, 220, 255),
           "yan_urun": (0, 200, 0), "ekmek": (60, 120, 170), "icecek": (255, 160, 0), "el": (0, 0, 255)}

GUVEN = 0.05
# sınıf başına en düşük güven ve en büyük kutu alanı (görüntü oranı)
SINIF_GUVEN = {"corba": 0.25, "ana_yemek": 0.20, "pilav_makarna": 0.25, "yan_urun": 0.20,
               "ekmek": 0.25, "icecek": 0.08, "el": 0.10}
SINIF_ALAN = {"corba": 0.09, "ana_yemek": 0.09, "pilav_makarna": 0.09, "yan_urun": 0.06,
              "ekmek": 0.06, "icecek": 0.06, "el": 0.45}
ALAN_CARPAN = 1.0  # --genis ile telefon fotoğraflarında (tabaklar büyük) 3 katına çıkar


def ic_ice(a, b):
    """a kutusunun ne kadarı b'nin içinde (0-1)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    alan = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / alan


def model_hazirla():
    from ultralytics import YOLO
    istem_listesi, istem_sinif = [], []
    for s in SINIFLAR:
        for i in ISTEMLER[s]:
            istem_listesi.append(i)
            istem_sinif.append(s)
    for ad in ADAYLAR:
        try:
            print(f"Model deneniyor: {ad}")
            m = YOLO(ad)
            try:
                m.set_classes(istem_listesi, m.get_text_pe(istem_listesi))
            except Exception:
                m.set_classes(istem_listesi)
            print(f"  -> kullanılıyor: {ad}")
            return m, ad, istem_sinif
        except Exception as e:
            print(f"  olmadı: {type(e).__name__}: {e}")
    raise RuntimeError("Hiçbir model yüklenemedi")


def main():
    global CIKTI, KAYNAKLAR, ALAN_CARPAN
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", nargs="*", default=None, help="fotoğraf klasörleri")
    ap.add_argument("--cikti", default=None, help="çıktı klasörü adı")
    ap.add_argument("--genis", action="store_true", help="telefon fotoğrafları: büyük kutulara izin ver")
    ap.add_argument("--onek", default="", help="kopyalanan dosya adlarına önek (örn. yurt)")
    arg = ap.parse_args()
    if arg.kaynak:
        KAYNAKLAR = [KOK / k for k in arg.kaynak]
    if arg.cikti:
        CIKTI = KOK / arg.cikti
    if arg.genis:
        ALAN_CARPAN = 3.0
    resimler = []
    for k in KAYNAKLAR:
        if k.exists():
            resimler += sorted(p for p in k.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"{len(resimler)} fotoğraf bulundu")
    if not resimler:
        return

    model, model_adi, istem_sinif = model_hazirla()

    if CIKTI.exists():
        shutil.rmtree(CIKTI)
    (CIKTI / "train" / "images").mkdir(parents=True)
    (CIKTI / "train" / "labels").mkdir(parents=True)
    (CIKTI / "onizleme").mkdir(parents=True)

    sayac = {s: 0 for s in SINIFLAR}
    bos_kalan = []
    for n, yol in enumerate(resimler, 1):
        img = cv2.imread(str(yol))
        if img is None:
            print(f"okunamadı: {yol.name}")
            continue
        h, w = img.shape[:2]
        sonuc = model.predict(img, conf=GUVEN, iou=0.6, agnostic_nms=False, max_det=100,
                              imgsz=960, verbose=False)[0]
        adaylar = []
        for b in sonuc.boxes:
            sinif = istem_sinif[int(b.cls)]
            g = float(b.conf)
            k = [float(v) for v in b.xyxy[0]]
            if g < SINIF_GUVEN[sinif]:
                continue
            if (k[2] - k[0]) * (k[3] - k[1]) / (w * h) > SINIF_ALAN[sinif] * ALAN_CARPAN:
                continue
            adaylar.append((g, sinif, k))
        adaylar.sort(key=lambda t: -t[0])
        secilen = []
        for g, sinif, k in adaylar:
            # daha güçlü bir kutunun içinde kalan / onu kapsayan aynı nesne kutularını at
            if any(ic_ice(k, k2) > 0.7 or ic_ice(k2, k) > 0.7 for _, s2, k2 in secilen
                   if s2 == sinif or (sinif != "el" and s2 != "el")):
                continue
            secilen.append((g, sinif, k))
        # el ve kol çoğu zaman iki ayrı kutu çıkıyor: birbirine değen el kutularını tek kutuda birleştir
        eller = [[g, k[:]] for g, s2, k in secilen if s2 == "el"]
        pay = 0.03 * w
        birlesti = True
        while birlesti and len(eller) > 1:
            birlesti = False
            for i in range(len(eller)):
                for j in range(i + 1, len(eller)):
                    a, b = eller[i][1], eller[j][1]
                    if a[0] - pay < b[2] and b[0] - pay < a[2] and a[1] - pay < b[3] and b[1] - pay < a[3]:
                        eller[i] = [max(eller[i][0], eller[j][0]),
                                    [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]]
                        del eller[j]
                        birlesti = True
                        break
                if birlesti:
                    break
        eller = [e for e in eller if (e[1][2] - e[1][0]) * (e[1][3] - e[1][1]) / (w * h) > 0.006]
        secilen = [t for t in secilen if t[1] != "el"] + [(g, "el", k) for g, k in eller]
        satirlar = []
        cizim = img.copy()
        for g, sinif, (x1, y1, x2, y2) in secilen:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            satirlar.append(f"{SINIFLAR.index(sinif)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            sayac[sinif] += 1
            r = RENKLER[sinif]
            cv2.rectangle(cizim, (int(x1), int(y1)), (int(x2), int(y2)), r, 3)
            cv2.putText(cizim, f"{sinif} {g:.2f}", (int(x1) + 4, int(y1) + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, r, 2)
        if not satirlar:
            bos_kalan.append(yol.name)
        ad = f"{arg.onek}__{n:03d}" if arg.onek else yol.stem
        if arg.onek:
            cv2.imwrite(str(CIKTI / "train" / "images" / (ad + ".jpg")), img)
        else:
            shutil.copy2(yol, CIKTI / "train" / "images" / yol.name)
        (CIKTI / "train" / "labels" / (ad + ".txt")).write_text("\n".join(satirlar), encoding="utf-8")
        cv2.imwrite(str(CIKTI / "onizleme" / (ad + ".jpg")), cv2.resize(cizim, (640, int(640 * h / w))))
        if n % 10 == 0:
            print(f"  {n}/{len(resimler)}")

    yaml = "train: train/images\nval: train/images\n\nnc: %d\nnames: [%s]\n" % (
        len(SINIFLAR), ", ".join(f"'{s}'" for s in SINIFLAR))
    (CIKTI / "data.yaml").write_text(yaml, encoding="utf-8")

    zip_yol = KOK / (CIKTI.name + ".zip")
    with zipfile.ZipFile(zip_yol, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(CIKTI / "data.yaml", "data.yaml")
        for alt in ("images", "labels"):
            for p in sorted((CIKTI / "train" / alt).iterdir()):
                z.write(p, f"train/{alt}/{p.name}")

    import random, numpy as np
    random.seed(1)
    on = sorted((CIKTI / "onizleme").glob("*.jpg"))
    sec = random.sample(on, min(12, len(on)))
    ims = [cv2.resize(cv2.imread(str(p)), (480, 270)) for p in sec]
    while len(ims) % 4:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(KOK / (CIKTI.name + "_ozet.jpg")),
                np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]))

    print("\n=== SONUÇ ===")
    print(f"Model: {model_adi}")
    for s, v in sayac.items():
        print(f"  {s}: {v} kutu")
    print(f"Hiç kutu çıkmayan fotoğraf: {len(bos_kalan)}")
    print(f"Zip: {zip_yol}")
    print("BITTI")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("HATA")
