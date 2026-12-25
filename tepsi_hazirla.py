"""
"Tepsi Analiz" (Roboflow, CC BY 4.0) Türk üniversite yemekhanesi tepsilerini bizim 7 sınıfa çevirir.

Girdi : hazir_veri/tepsi_rf/{train,valid,test}/{images,labels}  (29 Türk yemeği sınıfı)
Çıktı : hazir_veri/tepsi_yolo/train  (train + valid -> eğitim)
        hazir_veri/tepsi_yolo/test   (test -> hiç eğitilmeyen ayrı Türk yemekhanesi testi)
"""
from pathlib import Path

import cv2
import yaml

KOK = Path(__file__).resolve().parent
KAYNAK = KOK / "hazir_veri" / "tepsi_rf"
HEDEF = KOK / "hazir_veri" / "tepsi_yolo"
UZUN_KENAR = 1280

# bizim sınıflar: 0 corba, 1 ana_yemek, 2 pilav_makarna, 3 yan_urun, 4 ekmek, 5 icecek, 6 el
HARITA = {
    "Corba": 0,
    "Balik": 1, "Doner": 1, "EtYemegi": 1, "Kebap": 1, "Kofte": 1, "KuruFasulye": 1, "Manti": 1,
    "Nohut": 1, "Patlican": 1, "Pizza": 1, "Tavuk": 1, "Ispanak": 1, "Bezelye": 1,
    "BulgurPilavi": 2, "PirincPilavi": 2, "Makarna": 2, "Eriste": 2,
    "Cacik": 3, "Meyve": 3, "Meze": 3, "Salata": 3, "Tatli": 3, "Yogurt": 3, "Cigkofte": 3, "Patates": 3,
    "Ekmek": 4,
    "Icecek": 5, "Su": 5,
}


def main():
    adlar = yaml.safe_load(open(KAYNAK / "data.yaml", encoding="utf-8"))["names"]
    eksik = [a for a in adlar if a not in HARITA]
    if eksik:
        raise SystemExit(f"Haritada olmayan sınıflar: {eksik}")
    kutular = [0] * 7
    sayi = {"train": 0, "test": 0}
    for kaynak_bolum, hedef_bolum in (("train", "train"), ("valid", "train"), ("test", "test")):
        (HEDEF / hedef_bolum / "images").mkdir(parents=True, exist_ok=True)
        (HEDEF / hedef_bolum / "labels").mkdir(parents=True, exist_ok=True)
        for resim in sorted((KAYNAK / kaynak_bolum / "images").glob("*.jpg")):
            etiket = KAYNAK / kaynak_bolum / "labels" / (resim.stem + ".txt")
            yeni = []
            if etiket.exists():
                for s in etiket.read_text(encoding="utf-8").splitlines():
                    p = s.split()
                    if not p:
                        continue
                    v = [float(x) for x in p[1:]]
                    if len(v) == 4:
                        cx, cy, w, h = v
                    else:
                        xs, ys = v[0::2], v[1::2]
                        x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
                        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                    if w < 0.01 or h < 0.01:
                        continue
                    c = HARITA[adlar[int(p[0])]]
                    kutular[c] += 1
                    yeni.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            img = cv2.imread(str(resim))
            if img is None:
                continue
            k = UZUN_KENAR / max(img.shape[:2])
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            ad = "tepsi_" + resim.stem.split("_jpg")[0]
            cv2.imwrite(str(HEDEF / hedef_bolum / "images" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (HEDEF / hedef_bolum / "labels" / f"{ad}.txt").write_text("\n".join(yeni), encoding="utf-8")
            sayi[hedef_bolum] += 1
    print("Tepsi Analiz:", sayi)
    print("Kutu sayıları:", dict(zip(["corba", "ana_yemek", "pilav_makarna", "yan_urun", "ekmek", "icecek", "el"],
                                     kutular)))
    print("HAZIR")


if __name__ == "__main__":
    main()
