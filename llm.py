"""
LLM İLE FİYATLAMA (Ollama, internetsiz)

Akış: tespit edilen ürünler + fiyat listesi -> yerel LLM -> JSON fiş + Türkçe mesaj
Güvenlik: Fiyatı KOD da hesaplar. LLM'in fişi kodun fişiyle birebir tutmazsa
kodun fişi kullanılır ve hata kaydedilir. Yani LLM yanlış hesaplasa bile müşteri
yanlış ücret ödemez.

Tek başına test:  python llm.py
"""
from __future__ import annotations

import json
import re
import time

import ayarlar as A
from cekirdek import ascii_yap, fis_hesapla, para_yaz

FIS_SEMASI = {
    "type": "object",
    "properties": {
        "kalemler": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kod": {"type": "string"},
                    "urun": {"type": "string"},
                    "adet": {"type": "integer"},
                    "birim_fiyat": {"type": "number"},
                    "tutar": {"type": "number"},
                },
                "required": ["kod", "urun", "adet", "birim_fiyat", "tutar"],
            },
        },
        "toplam": {"type": "number"},
        "mesaj": {"type": "string"},
    },
    "required": ["kalemler", "toplam", "mesaj"],
}

SISTEM_ISTEMI = """Sen bir kafeterya kasasının fiyatlama asistanısın.
Görevin: tepside tespit edilen ürünleri fiyat listesiyle eşleştirip fişi hazırlamak.
Kurallar:
1. Yalnızca "tespit_edilen" listesindeki ürünleri fişe yaz. Ürün ekleme, çıkarma.
2. Her ürünün birim fiyatını "fiyat_listesi"nden "kod" ile bularak al.
3. tutar = adet x birim_fiyat. toplam = bütün tutarların toplamı.
4. "mesaj" alanına müşteriye doğrudan hitap eden tek cümlelik, kibar bir Türkçe mesaj yaz ve toplam tutarı söyle.
   Örnek: "Tepsinizde 1 Çorba ve 2 Ekmek var, toplam tutarınız 55 TL. Afiyet olsun!"
Yanıtı yalnızca istenen JSON biçiminde ver."""


def _istem(urunler: dict, fiyatlar: dict) -> str:
    girdi = {
        "fiyat_listesi": [
            {"kod": kod, "urun": bilgi["ad"], "birim_fiyat": bilgi["fiyat"]} for kod, bilgi in fiyatlar.items()
        ],
        "tespit_edilen": [{"kod": kod, "adet": int(adet)} for kod, adet in sorted(urunler.items()) if adet > 0],
        "para_birimi": A.PARA_BIRIMI,
    }
    return json.dumps(girdi, ensure_ascii=False)


def _istemci(zaman_asimi=None):
    import ollama

    return ollama.Client(host=A.LLM_ADRES, timeout=zaman_asimi or A.LLM_ZAMAN_ASIMI)


def _sohbet(istemci, model, mesajlar):
    import ollama

    ortak = dict(model=model, messages=mesajlar, format=FIS_SEMASI,
                 options={"temperature": 0}, keep_alive="30m")
    try:
        return istemci.chat(think=False, **ortak)  # hız için "düşünme" kapalı
    except ollama.ResponseError as e:
        if "think" in str(e).lower():  # düşünme desteği olmayan modeller
            return istemci.chat(**ortak)
        raise


def _norm(metin) -> str:
    return ascii_yap(str(metin)).lower().strip()


def fis_dogrula(llm_fis, kod_fisi) -> list:
    """LLM'in fişini kodun fişiyle karşılaştırır. Boş liste = tamamen doğru."""
    if not isinstance(llm_fis, dict) or not isinstance(llm_fis.get("kalemler"), list):
        return ["LLM yanıtı beklenen biçimde değil"]
    hatalar = []
    kalan = [k for k in llm_fis["kalemler"] if isinstance(k, dict)]
    for dogru in kod_fisi["kalemler"]:
        eslesen = next((k for k in kalan if _norm(k.get("kod", "")) == _norm(dogru["sinif"])), None)
        if eslesen is None:
            eslesen = next((k for k in kalan if _norm(k.get("urun", "")) == _norm(dogru["urun"])), None)
        if eslesen is None:
            hatalar.append(f"{dogru['urun']} fişte yok")
            continue
        kalan.remove(eslesen)
        try:
            if int(eslesen.get("adet", -1)) != dogru["adet"]:
                hatalar.append(f"{dogru['urun']}: adet {eslesen.get('adet')} yazılmış, doğrusu {dogru['adet']}")
            if abs(float(eslesen.get("birim_fiyat", -1)) - dogru["birim_fiyat"]) > 0.01:
                hatalar.append(f"{dogru['urun']}: birim fiyat {eslesen.get('birim_fiyat')} yazılmış, "
                               f"doğrusu {dogru['birim_fiyat']:g}")
            if abs(float(eslesen.get("tutar", -1)) - dogru["tutar"]) > 0.01:
                hatalar.append(f"{dogru['urun']}: tutar {eslesen.get('tutar')} yazılmış, doğrusu {dogru['tutar']:g}")
        except (TypeError, ValueError):
            hatalar.append(f"{dogru['urun']}: sayısal olmayan değer")
    for fazla in kalan:
        hatalar.append(f"fazladan kalem: {fazla.get('urun') or fazla.get('kod')}")
    try:
        if abs(float(llm_fis.get("toplam", -1)) - kod_fisi["toplam"]) > 0.01:
            hatalar.append(f"toplam {llm_fis.get('toplam')} yazılmış, doğrusu {kod_fisi['toplam']:g}")
    except (TypeError, ValueError):
        hatalar.append("toplam sayısal değil")
    return hatalar


def _toplam_mesajda_mi(mesaj: str, toplam: float) -> bool:
    for sayi in re.findall(r"\d+(?:[.,]\d+)*", mesaj or ""):
        adaylar = {sayi.replace(".", "").replace(",", "."), sayi.replace(",", "")}
        for aday in adaylar:
            try:
                if abs(float(aday) - toplam) < 0.01:
                    return True
            except ValueError:
                pass
    return False


def varsayilan_mesaj(kod_fisi) -> str:
    parcalar = [f"{k['adet']} {k['urun']}" for k in kod_fisi["kalemler"]]
    return f"Tepsinizde {', '.join(parcalar)} var. Toplam tutar {para_yaz(kod_fisi['toplam'])}. Afiyet olsun!"


def llm_fis_olustur(urunler: dict, fiyatlar: dict, model: str | None = None) -> dict:
    """Her durumda geçerli bir fiş döndürür. 'fis' alanı her zaman doğrulanmış (kodun) fişidir."""
    model = model or A.LLM_MODEL
    kod_fisi = fis_hesapla(urunler, fiyatlar)
    sonuc = {
        "fis": kod_fisi, "llm_fis": None, "mesaj": varsayilan_mesaj(kod_fisi), "mesaj_kaynagi": "kod",
        "dogrulama": "kapali", "hatalar": [], "sure_sn": 0.0, "model": model, "hata": None,
    }
    if not A.LLM_ACIK:
        return sonuc
    mesajlar = [{"role": "system", "content": SISTEM_ISTEMI}, {"role": "user", "content": _istem(urunler, fiyatlar)}]
    t0 = time.perf_counter()
    try:
        yanit = _sohbet(_istemci(), model, mesajlar)
        icerik = yanit.message.content or ""
        llm_fis = json.loads(icerik)
    except Exception as e:  # Ollama kapalı, model yok, zaman aşımı, bozuk JSON...
        sonuc.update(dogrulama="llm_yok", hata=f"{type(e).__name__}: {e}"[:300],
                     sure_sn=round(time.perf_counter() - t0, 2))
        return sonuc
    sonuc["sure_sn"] = round(time.perf_counter() - t0, 2)
    sonuc["llm_fis"] = llm_fis
    hatalar = fis_dogrula(llm_fis, kod_fisi)
    sonuc["hatalar"] = hatalar
    sonuc["dogrulama"] = "dogru" if not hatalar else "duzeltildi"
    mesaj = str(llm_fis.get("mesaj", "")).strip()
    if not hatalar and mesaj and _toplam_mesajda_mi(mesaj, kod_fisi["toplam"]):
        sonuc["mesaj"], sonuc["mesaj_kaynagi"] = mesaj, "llm"
    return sonuc


def llm_durumu(zaman_asimi: float = 3.0):
    """(hazır_mı, açıklama)"""
    if not A.LLM_ACIK:
        return False, "LLM kapalı (ayarlar.py)"
    try:
        cevap = _istemci(zaman_asimi).list()
    except Exception:
        return False, "Ollama çalışmıyor (Ollama uygulamasını aç)"
    adlar = set()
    for m in getattr(cevap, "models", None) or []:
        ad = getattr(m, "model", None) or getattr(m, "name", None)
        if ad:
            adlar.add(ad)
    hedef = A.LLM_MODEL if ":" in A.LLM_MODEL else A.LLM_MODEL + ":latest"
    if hedef in adlar:
        return True, f"{A.LLM_MODEL} hazır"
    return False, f"{A.LLM_MODEL} yok: terminalde 'ollama pull {A.LLM_MODEL}' yaz"


def isit():
    """Modeli belleğe yükler; ilk fiş beklemeden gelsin diye uygulama açılırken çağrılır."""
    try:
        _istemci(A.LLM_ZAMAN_ASIMI).generate(model=A.LLM_MODEL, prompt="", keep_alive="30m")
        return True
    except Exception:
        return False


if __name__ == "__main__":
    from collections import Counter

    from cekirdek import fiyatlari_yukle

    hazir, aciklama = llm_durumu()
    print(f"LLM durumu: {aciklama}")
    fiyatlar = fiyatlari_yukle()
    ornek = Counter({k: a for k, a in zip(list(fiyatlar)[:3], (1, 1, 2))})
    print(f"Örnek tepsi: {dict(ornek)}")
    for deneme in range(2):  # ilki modeli yükler, ikincisi gerçek hızı gösterir
        s = llm_fis_olustur(ornek, fiyatlar)
        print(f"\n[{deneme + 1}. deneme] doğrulama={s['dogrulama']}  süre={s['sure_sn']} sn")
        if s["hata"]:
            print("Hata:", s["hata"])
        if s["hatalar"]:
            print("LLM hataları:", s["hatalar"])
        print("LLM'in fişi:", json.dumps(s["llm_fis"], ensure_ascii=False, indent=2))
        print("Mesaj:", s["mesaj"])
