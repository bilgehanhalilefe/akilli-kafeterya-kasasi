"""
DEĞERLENDİRME: rapordaki "Deneysel Sonuçlar" bölümünün sayıları buradan çıkar.

  python degerlendir.py --veri "C:\\Users\\...\\kafeterya.v1i.yolov8"         (test bölümü)
  python degerlendir.py --veri "..." --llm                                     (LLM doğruluğu da ölçülür)
  python degerlendir.py --veri "..." --bolum valid                             (test yoksa)

Gerçek değerler Roboflow etiketlerinden okunur:
  - etikette 'el' varsa beklenen sonuç: EL (fiyat verilmemeli)
  - SUPHELI_SINIFLAR'dan biri varsa: SUPHELI
  - dosya adı 'kamera_kapali__' ile başlıyorsa: KAMERA
  - yemek varsa: ONAY (ürünler ve toplam tam doğru olmalı), hiçbir şey yoksa: BOS
Çıktılar: degerlendirme/<tarih_saat>/  (sonuclar.json, goruntu_bazinda.csv, rapor_tablosu.md, hatalar/)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import ayarlar as A
import cekirdek as C

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def senaryo_bul(dosya: Path) -> str:
    ad = dosya.name
    return ad.split("__")[0] if "__" in ad else "belirsiz"


def gercek_degerler(etiket: Path, sinif_adlari: list, paket, senaryo: str):
    sayac = Counter()
    if etiket.exists():
        for satir in etiket.read_text(encoding="utf-8").splitlines():
            parca = satir.split()
            if parca:
                i = int(float(parca[0]))
                if 0 <= i < len(sinif_adlari):
                    sayac[sinif_adlari[i]] += 1
    yemekler = Counter({s: a for s, a in sayac.items() if s in paket.fiyatlar})
    if senaryo.startswith("kamera"):
        beklenen = C.KAMERA
    elif sayac.get(paket.el_sinifi):
        beklenen = C.EL
    elif any(sayac.get(s) for s in A.SUPHELI_SINIFLAR):
        beklenen = C.SUPHELI
    elif yemekler:
        beklenen = C.ONAY
    else:
        beklenen = C.BOS
    return yemekler, beklenen


def sayi(x, basamak=1) -> str:
    return "-" if x is None else f"{x:.{basamak}f}".replace(".", ",")


def oran(a, b) -> str:
    return f"{a}/{b} (%{100 * a / b:.1f})".replace(".", ",") if b else "-"


def main():
    ap = argparse.ArgumentParser(description="Test setinde sistem değerlendirmesi")
    ap.add_argument("--veri", required=True, help="Roboflow klasörü (içinde data.yaml)")
    ap.add_argument("--bolum", default="test", help="test / valid")
    ap.add_argument("--model", default=None)
    ap.add_argument("--llm", action="store_true", help="LLM fiyatlama doğruluğunu da ölç")
    ap.add_argument("--map-yok", action="store_true", help="mAP hesaplamayı atla")
    a = ap.parse_args()

    veri_klasoru = Path(a.veri)
    if veri_klasoru.suffix in (".yaml", ".yml"):
        veri_klasoru = veri_klasoru.parent
    sinif_adlari = C.sinif_adlari_oku(veri_klasoru)
    resim_klasoru = veri_klasoru / a.bolum / "images"
    etiket_klasoru = veri_klasoru / a.bolum / "labels"
    if not resim_klasoru.is_dir():
        raise SystemExit(f"{resim_klasoru} yok. Roboflow'da test bölümüne görüntü koyduğundan emin ol.")
    paket = C.model_yukle(a.model)
    if paket.yedek_mod:
        raise SystemExit("modeller/best.pt yok; önce modeli eğit (egit.py).")

    cikti = A.KLASOR / "degerlendirme" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (cikti / "hatalar").mkdir(parents=True, exist_ok=True)
    if a.llm:
        import llm as L
        print("LLM:", L.llm_durumu()[1])
        L.isit()

    satirlar, sureler, llm_sureler = [], [], []
    llm_sonuc = Counter()
    resimler = sorted(p for p in resim_klasoru.iterdir() if p.suffix.lower() in UZANTILAR)
    print(f"{len(resimler)} görüntü değerlendiriliyor...")
    for i, yol in enumerate(resimler, 1):
        kare = C.resim_oku(yol)
        if kare is None:
            print(f"  okunamadı: {yol.name}")
            continue
        senaryo = senaryo_bul(yol)
        gercek, beklenen = gercek_degerler(etiket_klasoru / (yol.stem + ".txt"), sinif_adlari, paket, senaryo)
        kd = C.tek_kare_analiz(paket, kare)
        if kd.durum != C.KAMERA:
            sureler.append(kd.tespit_ms)
        tahmin_urun = Counter(kd.urunler) if kd.durum == C.ONAY else Counter()
        if beklenen == C.ONAY:
            dogru = kd.durum == C.ONAY and C.urun_anahtari(tahmin_urun) == C.urun_anahtari(gercek)
        elif beklenen in C.UYARI_DURUMLARI:
            dogru = kd.durum in C.UYARI_DURUMLARI  # hile yakalandı: fiyat verilmedi
        else:
            dogru = kd.durum == C.BOS
        gercek_toplam = C.fis_hesapla(gercek, paket.fiyatlar)["toplam"]
        satir = {
            "dosya": yol.name, "senaryo": senaryo, "beklenen": beklenen, "tahmin": kd.durum,
            "dogru": dogru, "gercek_urunler": dict(gercek), "tahmin_urunler": dict(tahmin_urun),
            "gercek_toplam": gercek_toplam, "tahmin_toplam": kd.fis["toplam"] if kd.fis else "",
            "nedenler": " | ".join(kd.nedenler), "tespit_ms": round(kd.tespit_ms, 1),
            "llm_dogrulama": "", "llm_sure_sn": "",
        }
        if a.llm and kd.durum == C.ONAY:
            s = L.llm_fis_olustur(kd.urunler, paket.fiyatlar)
            satir["llm_dogrulama"], satir["llm_sure_sn"] = s["dogrulama"], s["sure_sn"]
            llm_sonuc[s["dogrulama"]] += 1
            if s["dogrulama"] != "llm_yok":
                llm_sureler.append(s["sure_sn"])
        if not dogru:
            C.resim_yaz(cikti / "hatalar" / f"{beklenen}_to_{kd.durum}__{yol.stem}.jpg", C.ciz(kare, kd), 85)
        satirlar.append(satir)
        if i % 20 == 0:
            print(f"  {i}/{len(resimler)}")

    # ---------------------------------------------------------------- ÖZET
    normal = [s for s in satirlar if s["beklenen"] == C.ONAY]
    hileli = [s for s in satirlar if s["beklenen"] in C.UYARI_DURUMLARI]
    bos = [s for s in satirlar if s["beklenen"] == C.BOS]
    ozet = {
        "goruntu_sayisi": len(satirlar),
        "normal_sayisi": len(normal),
        "dogru_tutar": sum(s["dogru"] for s in normal),
        "yanlis_alarm": sum(s["tahmin"] in C.UYARI_DURUMLARI for s in normal),
        "hileli_sayisi": len(hileli),
        "hile_yakalanan": sum(s["dogru"] for s in hileli),
        "hile_dogru_tur": sum(s["tahmin"] == s["beklenen"] for s in hileli),
        "bos_sayisi": len(bos),
        "bos_dogru": sum(s["dogru"] for s in bos),
        "ortalama_tespit_ms": round(statistics.mean(sureler), 1) if sureler else None,
        "llm": dict(llm_sonuc),
        "ortalama_llm_sn": round(statistics.mean(llm_sureler), 2) if llm_sureler else None,
    }
    senaryolar = defaultdict(lambda: [0, 0])
    for s in satirlar:
        senaryolar[s["senaryo"]][0] += s["dogru"]
        senaryolar[s["senaryo"]][1] += 1
    ozet["senaryolar"] = {k: {"dogru": v[0], "toplam": v[1]} for k, v in sorted(senaryolar.items())}

    if not a.map_yok:
        try:
            yaml_yolu = C.veri_yaml_hazirla(veri_klasoru)
            m = paket.model.val(data=str(yaml_yolu), split="test" if a.bolum == "test" else "val",
                                imgsz=A.GORUNTU_BOYUTU, device=A.CIHAZ, project=str(cikti), name="yolo",
                                verbose=False)
            ozet["mAP50"], ozet["mAP50_95"] = round(float(m.box.map50), 3), round(float(m.box.map), 3)
            ozet["sinif_ap50"] = {paket.model.names[int(c)]: round(float(v), 3)
                                  for c, v in zip(m.box.ap_class_index, m.box.ap50)}
        except Exception as e:
            print(f"[UYARI] mAP hesaplanamadı: {e}")

    with open(cikti / "sonuclar.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    with open(cikti / "goruntu_bazinda.csv", "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()) if satirlar else ["dosya"], delimiter=";")
        yazici.writeheader()
        for s in satirlar:
            yazici.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in s.items()})

    tablo = ["| Ölçüt | Sonuç |", "|---|---|", f"| Test görüntüsü | {ozet['goruntu_sayisi']} |"]
    if "mAP50" in ozet:
        tablo += [f"| mAP50 | {ozet['mAP50']:.3f} |", f"| mAP50-95 | {ozet['mAP50_95']:.3f} |"]
    tablo += [
        f"| Doğru tutar oranı (normal tepsi) | {oran(ozet['dogru_tutar'], ozet['normal_sayisi'])} |",
        f"| Yanlış alarm oranı (normal tepsi) | {oran(ozet['yanlis_alarm'], ozet['normal_sayisi'])} |",
        f"| Hile yakalama oranı (fiyat verilmedi) | {oran(ozet['hile_yakalanan'], ozet['hileli_sayisi'])} |",
        f"| Boş tepsi doğru | {oran(ozet['bos_dogru'], ozet['bos_sayisi'])} |",
        f"| Ortalama tespit süresi | {sayi(ozet['ortalama_tespit_ms'])} ms |",
    ]
    if a.llm:
        llm_toplam = sum(llm_sonuc.values())
        tablo += [f"| LLM fiyatlama doğruluğu | {oran(llm_sonuc.get('dogru', 0), llm_toplam)} |",
                  f"| LLM ortalama süre | {sayi(ozet['ortalama_llm_sn'], 2)} sn |"]
    tablo += ["", "| Senaryo | Doğru / Toplam |", "|---|---|"]
    tablo += [f"| {k} | {oran(v['dogru'], v['toplam'])} |" for k, v in ozet["senaryolar"].items()]
    if ozet.get("sinif_ap50"):
        tablo += ["", "| Sınıf | AP50 |", "|---|---|"]
        tablo += [f"| {k} | {v:.3f} |" for k, v in ozet["sinif_ap50"].items()]
    (cikti / "rapor_tablosu.md").write_text("\n".join(tablo) + "\n", encoding="utf-8")
    print("\n" + "\n".join(tablo))
    print(f"\nÇıktılar: {cikti}")


if __name__ == "__main__":
    main()
