"""
UNIMIB2016 (İtalyan üniversite yemekhanesi, 1000 tepsi) veri setini bizim 7 sınıfa çevirir.

Girdi : hazir_veri/unimib_rf/{train,valid,test}/{images,labels}  (Roboflow, YOLOv8 çokgen etiket)
Çıktı : hazir_veri/unimib_yolo/{images,labels}                    (kutu etiket, 1280 piksel)

- 72 İtalyan yemeği, HARITA ile bizim kategorilere bağlanır.
- Çokgenler kutuya çevrilir.
- "Tanımlanamayan beyaz yemek" içeren tepsiler tamamen atlanır.
- UNIMIB'de içecekler etiketli değil: şişe/bardak arka plan sanılmasın diye mevcut modelimiz
  (modeller/best.pt) içecekleri işaretler, 0,50 üstü güvenle bulunanlar etikete eklenir.
"""
from pathlib import Path

import cv2

import ayarlar as A

KOK = Path(__file__).resolve().parent
KAYNAK = KOK / "hazir_veri" / "unimib_rf"
HEDEF = KOK / "hazir_veri" / "unimib_yolo"
UZUN_KENAR = 1280

# bizim sınıflar: 0 corba, 1 ana_yemek, 2 pilav_makarna, 3 yan_urun, 4 ekmek, 5 icecek, 6 el
CORBA = ["crema_zucca_e_fagioli", "minestra", "minestra_lombarda", "passato_alla_piemontese",
         "pasta_e_ceci", "pasta_e_fagioli"]
ANA = ["arrosto", "arrosto_di_vitello", "bruscitt", "cotoletta", "guazzetto_di_calamari",
       "medaglioni_di_carne", "merluzzo_alle_olive", "pesce_-filetto-", "pesce_2_-filetto-",
       "polpette_di_carne", "roastbeef", "rosbeef", "salmone_-da_menu_sembra_spada_in_realta-",
       "scaloppine", "stinco_di_maiale", "lasagna_alla_bolognese", "pizza",
       "torta_salata_-alla_valdostana-", "torta_salata_3", "torta_salata_rustica_-zucchine-",
       "torta_salata_spinaci_e_ricotta",
       # pişmiş sebze yemekleri: raporda "sebze yemekleri = ana yemek" kuralı
       "spinaci", "fagiolini", "piselli", "carote", "cavolfiore", "finocchi_in_umido",
       "finocchi_gratinati", "zucchine_umido"]
PILAV_MAKARNA = ["orecchiette_-ragu-", "pasta_bianco", "pasta_cozze_e_vongole", "pasta_mare_e_monti",
                 "pasta_pancetta_e_zucchine", "pasta_pesto_besciamella_e_cornetti",
                 "pasta_ricotta_e_salsiccia", "pasta_sugo", "pasta_sugo_pesce", "pasta_sugo_vegetariano",
                 "pasta_tonno", "pasta_tonno_e_piselli", "pasta_zafferano_e_piselli", "pizzoccheri",
                 "riso_bianco", "riso_sugo"]
YAN = ["insalata_mista", "rucola", "yogurt", "budino", "strudel", "torta_ananas", "torta_cioccolato_e_pere",
       "torta_crema", "torta_crema_2", "arancia", "banane", "mandarini", "mele", "pere",
       "patate-pure", "patate-pure_prosciutto", "patatine_fritte", "zucchine_impanate"]
EKMEK = ["pane", "focaccia_bianca"]
ATLA = ["cibo_bianco_non_identificato"]

HARITA = {}
for sinif, liste in ((0, CORBA), (1, ANA), (2, PILAV_MAKARNA), (3, YAN), (4, EKMEK)):
    for ad in liste:
        HARITA[ad] = sinif


def isimler():
    import yaml
    with open(KAYNAK / "data.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["names"]


def main():
    from ultralytics import YOLO

    adlar = isimler()
    eksik = [a for a in adlar if a not in HARITA and a not in ATLA]
    if eksik:
        raise SystemExit(f"Haritada olmayan sınıflar: {eksik}")
    (HEDEF / "images").mkdir(parents=True, exist_ok=True)
    (HEDEF / "labels").mkdir(parents=True, exist_ok=True)
    model = YOLO(str(A.MODEL_YOLU))
    icecek_id = [k for k, v in model.names.items() if v == "icecek"][0]

    sayac = {"tepsi": 0, "atlanan": 0, "icecek_eklenen": 0}
    kutular = [0] * 7
    for bolum in ("train", "valid", "test"):
        for resim in sorted((KAYNAK / bolum / "images").glob("*.jpg")):
            etiket = KAYNAK / bolum / "labels" / (resim.stem + ".txt")
            satirlar = [s.split() for s in etiket.read_text(encoding="utf-8").splitlines() if s.strip()] \
                if etiket.exists() else []
            if any(adlar[int(p[0])] in ATLA for p in satirlar):
                sayac["atlanan"] += 1
                continue
            yeni = []
            for p in satirlar:
                xy = [float(v) for v in p[1:]]
                if len(xy) == 4:  # zaten kutu ise
                    cx, cy, w, h = xy
                else:
                    xs, ys = xy[0::2], xy[1::2]
                    x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
                    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                if w < 0.01 or h < 0.01:
                    continue
                s = HARITA[adlar[int(p[0])]]
                kutular[s] += 1
                yeni.append(f"{s} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            img = cv2.imread(str(resim))
            if img is None:
                continue
            k = UZUN_KENAR / max(img.shape[:2])
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

            # içecekleri mevcut modelle işaretle
            r = model.predict(img, conf=0.5, classes=[icecek_id], verbose=False, device=A.CIHAZ)[0]
            H, W = img.shape[:2]
            for b in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = b
                yeni.append(f"5 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                kutular[5] += 1
                sayac["icecek_eklenen"] += 1

            ad = "unimib_" + resim.stem.split("_jpg")[0]
            cv2.imwrite(str(HEDEF / "images" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (HEDEF / "labels" / f"{ad}.txt").write_text("\n".join(yeni), encoding="utf-8")
            sayac["tepsi"] += 1
            if sayac["tepsi"] % 100 == 0:
                print(f"  {sayac['tepsi']} tepsi hazır...")

    print("UNIMIB:", sayac)
    print("Kutu sayıları:", dict(zip(["corba", "ana_yemek", "pilav_makarna", "yan_urun", "ekmek", "icecek", "el"],
                                     kutular)))
    print("HAZIR")


if __name__ == "__main__":
    main()
