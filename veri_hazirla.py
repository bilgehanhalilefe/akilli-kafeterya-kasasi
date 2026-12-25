"""
Eğitim veri setini hazırlar: veri_seti/
- Ev fotoğrafları (etiket_on/, eski 5 sınıf) yeni kategori sınıflarına çevrilir
- Yurt yemekhanesi fotoğrafları (etiket_yurt/, elle düzeltilmiş) eklenir
- Ev: %85 eğitim / %15 doğrulama.  Yurt: 10 fotoğraf ayrı test (test_yurt), kalanı eğitim
- etiket_test/ varsa (ev test oturumu) test_ev olarak eklenir
- hazir_veri/unimib_yolo/ varsa (UNIMIB2016, İtalyan yemekhanesi) tamamı eğitime eklenir
"""
import random
import shutil
from pathlib import Path

import ayarlar  # noqa: F401  (konsol Türkçe karakter ayarı)

KOK = Path(__file__).resolve().parent
HEDEF = KOK / "veri_seti"
SINIFLAR = ["corba", "ana_yemek", "pilav_makarna", "yan_urun", "ekmek", "icecek", "el"]
# eski ev etiketleri: corba, makarna, ekmek, su, el
ESKI_HARITA = {0: 0, 1: 2, 2: 4, 3: 5, 4: 6}
ESKI_EL = 4

# Kontrolde etiketi hatalı bulunan ev fotoğrafları (dosya adında geçen parça)
CIKAR = ["005435", "005454", "012907", "013037_831865", "013251_600257", "013453", "013455",
         "013459", "012850", "013029", "013035", "013052", "013327", "012921", "013034_996749",
         "012714"]
EL_SIL = ["013754", "012516"]   # görüntüde el yok, 'el' kutusu yanlış
YURT_TEST_SAYI = 10
UNIMIB_DOGRULAMA = 100   # UNIMIB'den doğrulamaya ayrılan tepsi
KENDI_TEKRAR = 3         # kendi fotoğraflarımızın eğitimdeki ağırlığı
TEPSI_TEKRAR = 2         # Türk yemekhanesi (Tepsi Analiz) fotoğraflarının ağırlığı


def oku(etiket: Path):
    if not etiket.exists():
        return []
    return [s for s in etiket.read_text(encoding="utf-8").split("\n") if s.strip()]


def yaz(liste, bolum, sayac, tekrar=1):
    """tekrar>1: aynı fotoğraf farklı adla birden çok kez eklenir (kendi verimizin ağırlığını artırmak için)."""
    (HEDEF / bolum / "images").mkdir(parents=True, exist_ok=True)
    (HEDEF / bolum / "labels").mkdir(parents=True, exist_ok=True)
    for resim, satirlar in liste:
      for t in range(tekrar):
        ad = resim.stem if t == 0 else f"{resim.stem}_k{t}"
        shutil.copy2(resim, HEDEF / bolum / "images" / (ad + resim.suffix))
        (HEDEF / bolum / "labels" / (ad + ".txt")).write_text("\n".join(satirlar), encoding="utf-8")
        for s in satirlar:
            sayac.setdefault(bolum, {k: 0 for k in SINIFLAR})[SINIFLAR[int(s.split()[0])]] += 1
    print(f"  {bolum}: {len(liste)} fotoğraf" + (f" (x{tekrar})" if tekrar > 1 else ""))


def main():
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    random.seed(0)
    sayac = {}

    # --- Ev fotoğrafları ---
    kaynak = KOK / "etiket_on" / "train"
    ev = []
    for r in sorted(kaynak.glob("images/*.jpg")):
        if any(c in r.stem for c in CIKAR):
            continue
        satirlar = oku(kaynak / "labels" / (r.stem + ".txt"))
        if any(e in r.stem for e in EL_SIL):
            satirlar = [s for s in satirlar if int(s.split()[0]) != ESKI_EL]
        yeni = []
        for s in satirlar:
            p = s.split()
            p[0] = str(ESKI_HARITA[int(p[0])])
            yeni.append(" ".join(p))
        ev.append((r, yeni))
    random.shuffle(ev)
    n_val = max(1, round(len(ev) * 0.15))
    print(f"Ev: {len(ev)} fotoğraf")

    # --- Yurt fotoğrafları ---
    yk = KOK / "etiket_yurt" / "train"
    yurt = [(r, oku(yk / "labels" / (r.stem + ".txt"))) for r in sorted(yk.glob("images/*.jpg"))]
    random.shuffle(yurt)
    print(f"Yurt: {len(yurt)} fotoğraf")

    # --- Ek ev eğitim oturumu (yeni sınıflarla etiketli, varsa) ---
    ek = []
    e2 = KOK / "etiket_egitim2" / "train"
    if e2.exists():
        ek = [(r, oku(e2 / "labels" / (r.stem + ".txt"))) for r in sorted(e2.glob("images/*.jpg"))]
        print(f"Ek ev eğitimi: {len(ek)} fotoğraf")
    e3 = KOK / "etiket_egitim3" / "train"
    if e3.exists():
        ek3 = [(r, oku(e3 / "labels" / (r.stem + ".txt"))) for r in sorted(e3.glob("images/*.jpg"))]
        ek += ek3
        print(f"Ek ev eğitimi 3 (açık renkli çorba): {len(ek3)} fotoğraf")

    # --- UNIMIB2016 hazır veri seti (unimib_hazirla.py ile çevrilmiş, varsa) ---
    un = []
    uk = KOK / "hazir_veri" / "unimib_yolo"
    if uk.exists():
        un = [(r, oku(uk / "labels" / (r.stem + ".txt"))) for r in sorted(uk.glob("images/*.jpg"))]
        random.shuffle(un)
        print(f"UNIMIB: {len(un)} fotoğraf ({UNIMIB_DOGRULAMA} tanesi doğrulamaya, kalanı eğitime)")

    # --- Tepsi Analiz (Türk üniversite yemekhanesi, tepsi_hazirla.py ile çevrilmiş, varsa) ---
    tp_train, tp_test = [], []
    tk2 = KOK / "hazir_veri" / "tepsi_yolo"
    if tk2.exists():
        tp_train = [(r, oku(tk2 / "train" / "labels" / (r.stem + ".txt"))) for r in sorted((tk2 / "train").glob("images/*.jpg"))]
        tp_test = [(r, oku(tk2 / "test" / "labels" / (r.stem + ".txt"))) for r in sorted((tk2 / "test").glob("images/*.jpg"))]
        print(f"Tepsi Analiz: {len(tp_train)} eğitim, {len(tp_test)} test")

    # Kendi verimiz (ev + yurt) UNIMIB'e göre az olduğu için eğitimde KENDI_TEKRAR kez kullanılır.
    yaz(ev[n_val:] + yurt[YURT_TEST_SAYI:] + ek, "train", sayac, tekrar=KENDI_TEKRAR if un else 1)
    if un:
        yaz(un[UNIMIB_DOGRULAMA:], "train", sayac)
    if tp_train:
        yaz(tp_train, "train", sayac, tekrar=TEPSI_TEKRAR)
    if tp_test:
        yaz(tp_test, "test_tepsi", sayac)
    # Doğrulama: ev + UNIMIB'den ayrılan tepsiler (ana yemek ve yan ürün de içersin diye)
    yaz(ev[:n_val] + un[:UNIMIB_DOGRULAMA], "valid", sayac)
    if yurt:
        yaz(yurt[:YURT_TEST_SAYI], "test_yurt", sayac)

    # --- Ev test oturumu (varsa) ---
    tk = KOK / "etiket_test" / "train"
    if tk.exists():
        yaz([(r, oku(tk / "labels" / (r.stem + ".txt"))) for r in sorted(tk.glob("images/*.jpg"))],
            "test_ev", sayac)

    (HEDEF / "data.yaml").write_text(
        "train: train/images\nval: valid/images\n\nnc: %d\nnames: [%s]\n"
        % (len(SINIFLAR), ", ".join(f"'{s}'" for s in SINIFLAR)), encoding="utf-8")
    for b, s in sayac.items():
        print(f"Kutu sayıları ({b}):", s)
    print("HAZIR")


if __name__ == "__main__":
    main()
