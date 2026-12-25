"""
AKILLI KAFETERYA KASASI - ARAYÜZ
Çalıştır:   python app.py
Video ile:  python app.py --kaynak demo.mp4     (kamera yoksa ya da yedek demo için)
Tarayıcıda http://127.0.0.1:7860 kendiliğinden açılır. İnternet gerekmez.
"""
from __future__ import annotations

import argparse
import html
import os
import threading
import time

import ayarlar as A

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
if A.MODEL_YOLU.exists():
    os.environ.setdefault("YOLO_OFFLINE", "1")  # eğitilmiş model varsa hiçbir şey indirilmez

import cv2  # noqa: E402
import gradio as gr  # noqa: E402

import cekirdek as C  # noqa: E402
import llm as L  # noqa: E402

RENK = {C.BOS: "#6b7280", C.OLCULUYOR: "#b45309", C.ONAY: "#15803d",
        C.EL: "#b91c1c", C.SUPHELI: "#c2410c", C.KAMERA: "#b91c1c"}
IKON = {C.BOS: "🍽️", C.OLCULUYOR: "🔍", C.ONAY: "✅", C.EL: "✋", C.SUPHELI: "⚠️", C.KAMERA: "📷"}


def _kucult(kare, genislik=A.EKRAN_GENISLIK):
    h, w = kare.shape[:2]
    if w <= genislik:
        return kare
    return cv2.resize(kare, (genislik, int(h * genislik / w)), interpolation=cv2.INTER_AREA)


class CanliKasa:
    """Kamera döngüsünü arka planda çalıştırır; arayüz en son durumu buradan okur."""

    def __init__(self, paket: C.ModelPaketi, kaynak=None):
        self.paket = paket
        self.kaynak = kaynak
        self.kasa = C.Kasa(paket)
        self.kayit = C.Kayitci()
        self.kilit = threading.Lock()
        self.ekran, self.durum, self.fps, self.hata = None, None, 0.0, None
        self.llm_sonuclari, self.llm_bekleyen = {}, set()
        self.llm_bilgi = (False, "kontrol ediliyor...")
        self._son_kayit_durumu = None
        self._sifirla_istegi = False

    def baslat(self):
        threading.Thread(target=self._dongu, daemon=True).start()
        threading.Thread(target=self._llm_izle, daemon=True).start()
        return self

    def sifirla(self):
        self._sifirla_istegi = True

    def _llm_izle(self):
        self.llm_bilgi = L.llm_durumu()
        if self.llm_bilgi[0]:
            L.isit()
        while True:
            time.sleep(10)
            self.llm_bilgi = L.llm_durumu()

    def _dongu(self):
        try:
            okuyucu = C.KameraOkuyucu(self.kaynak).baslat()
        except Exception as e:
            self.hata = str(e)
            return
        son_sayac, zamanlar = -1, []
        while True:
            if self._sifirla_istegi:
                self.kasa.sifirla()
                self._sifirla_istegi, self._son_kayit_durumu = False, None
            kare, sayac = okuyucu.son_kare()
            if kare is None or sayac == son_sayac:
                self.hata = okuyucu.hata
                time.sleep(0.005)
                continue
            son_sayac = sayac
            try:
                kd = self.kasa.guncelle(kare)
            except Exception as e:
                self.hata = f"İşleme hatası: {type(e).__name__}: {e}"
                time.sleep(0.3)
                continue
            cizim = C.ciz(kare, kd)
            self._olaylar(kd, cizim)
            zamanlar = (zamanlar + [time.perf_counter()])[-20:]
            fps = (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
            ekran = cv2.cvtColor(_kucult(cizim), cv2.COLOR_BGR2RGB)
            with self.kilit:
                self.ekran, self.durum, self.fps, self.hata = ekran, kd, fps, okuyucu.hata

    def _olaylar(self, kd, cizim):
        if kd.durum == C.ONAY and kd.islem_no not in self.llm_sonuclari and kd.islem_no not in self.llm_bekleyen:
            self.llm_bekleyen.add(kd.islem_no)  # yeni fiş: LLM fiyatlasın
            threading.Thread(target=self._llm_calistir, args=(kd,), daemon=True).start()
            self.kayit.yaz("ONAY", kd, cizim)
        if kd.durum != self._son_kayit_durumu:
            if kd.durum in C.UYARI_DURUMLARI:
                self.kayit.yaz(kd.durum, kd, cizim)  # her uyarının görüntüsü saklanır
            self._son_kayit_durumu = kd.durum

    def _llm_calistir(self, kd):
        sonuc = L.llm_fis_olustur(kd.urunler, self.paket.fiyatlar)
        with self.kilit:
            self.llm_sonuclari[kd.islem_no] = sonuc
            self.llm_bekleyen.discard(kd.islem_no)
            for eski in sorted(self.llm_sonuclari)[:-50]:
                self.llm_sonuclari.pop(eski, None)
        self.kayit.yaz("LLM", kd, None, sonuc)

    def anlik(self):
        with self.kilit:
            kd = self.durum
            onayda = kd is not None and kd.durum == C.ONAY
            llm = self.llm_sonuclari.get(kd.islem_no) if onayda else None
            bekliyor = onayda and kd.islem_no in self.llm_bekleyen
            return self.ekran, kd, llm, bekliyor, self.fps, self.hata


# ------------------------------------------------------------------ GÖRÜNÜM PARÇALARI
def _kutu(renk, ikon, baslik, satirlar, ek=""):
    alt = "".join(f"<div style='font-size:15px;margin-top:4px'>• {html.escape(s)}</div>" for s in satirlar)
    return (f"<div style='background:{renk};color:#fff;padding:18px 20px;border-radius:14px'>"
            f"<div style='font-size:26px;font-weight:700'>{ikon} {html.escape(baslik)}</div>{alt}{ek}</div>")


def durum_html(kd, hata=None):
    if kd is None:
        return _kutu("#7f1d1d", "⛔", "Kamera hatası", [hata]) if hata else _kutu("#6b7280", "⏳", "Kamera açılıyor...", [])
    ek = ""
    if kd.durum == C.OLCULUYOR:
        ek = ("<div style='background:rgba(255,255,255,.3);border-radius:6px;height:10px;margin-top:10px'>"
              f"<div style='background:#fff;width:{int(kd.ilerleme * 100)}%;height:10px;border-radius:6px'></div></div>")
    if kd.durum == C.ONAY and kd.fis:
        ek = f"<div style='font-size:42px;font-weight:800;margin-top:6px'>{C.para_yaz(kd.fis['toplam'])}</div>"
    satirlar = list(kd.nedenler) + ([hata] if hata else [])
    return _kutu(RENK.get(kd.durum, "#6b7280"), IKON.get(kd.durum, ""), kd.mesaj, satirlar, ek)


def fis_md(kd, fiyatlar):
    if kd is None or kd.durum != C.ONAY or not kd.fis:
        if kd is not None and kd.urunler:
            gorulen = ", ".join(f"{a} × {fiyatlar[s]['ad']}" for s, a in sorted(kd.urunler.items()) if s in fiyatlar)
            return (f"### 🧾 Fiş\nGörülen: {gorulen}\n\n"
                    "_Fiyat, tepsi sabitlenince ve uyarı yokken kesinleşir._")
        return "### 🧾 Fiş\n_Henüz fiş yok._"
    satirlar = ["| Ürün | Adet | Birim | Tutar |", "|---|---:|---:|---:|"]
    for k in kd.fis["kalemler"]:
        satirlar.append(f"| {k['urun']} | {k['adet']} | {C.para_yaz(k['birim_fiyat'])} | {C.para_yaz(k['tutar'])} |")
    satirlar.append(f"| **Toplam** | | | **{C.para_yaz(kd.fis['toplam'])}** |")
    no = f" (işlem #{kd.islem_no})" if kd.islem_no else ""
    return f"### 🧾 Fiş{no}\n" + "\n".join(satirlar)


def llm_md(llm, bekliyor, kd):
    baslik = f"### 🤖 LLM ile fiyatlama ({A.LLM_MODEL})"
    if kd is None or kd.durum != C.ONAY:
        return baslik + "\n_Fiş kesinleşince LLM fiyatlamayı yapar._"
    if bekliyor or llm is None:
        return baslik + "\n⏳ _LLM fişi hazırlıyor..._"
    d = llm["dogrulama"]
    if d == "dogru":
        kontrol = f"✅ **Kod kontrolü:** LLM'in hesabı doğru ({llm['sure_sn']} sn)"
    elif d == "duzeltildi":
        kontrol = (f"⚠️ **LLM hata yaptı, kod düzeltti** ({llm['sure_sn']} sn)\n"
                   + "\n".join(f"- {h}" for h in llm["hatalar"]))
    elif d == "llm_yok":
        kontrol = f"❌ **LLM'e ulaşılamadı**, fiş kodla hazırlandı.\n\n`{llm['hata']}`"
    else:
        kontrol = "LLM kapalı (ayarlar.py), fiş kodla hazırlandı."
    yazan = "LLM" if llm["mesaj_kaynagi"] == "llm" else "kod"
    return f"{baslik}\n> {llm['mesaj']}\n\n_Mesajı yazan: {yazan}_\n\n{kontrol}"


def sistem_md(paket, llm_bilgi, kd, fps):
    model = paket.model_adi + (" (deneme modu: hazır COCO modeli)" if paket.yedek_mod else "")
    parcalar = [f"Model: {model}", ("🟢 " if llm_bilgi[0] else "🔴 ") + f"LLM: {llm_bilgi[1]}", f"{fps:.1f} FPS"]
    if kd is not None:
        o = kd.kare.olcum
        parcalar.append(f"tespit {kd.tespit_ms:.0f} ms")
        parcalar.append(f"parlaklık {o['parlaklik']:.0f} · std {o['std']:.0f} · keskinlik {o['keskinlik']:.0f}")
    return " | ".join(parcalar)


def fiyat_tablosu(paket):
    satirlar = ["| Sınıf adı (Roboflow) | Ürün | Fiyat |", "|---|---|---:|"]
    for kod, b in paket.fiyatlar.items():
        satirlar.append(f"| `{kod}` | {b['ad']} | {C.para_yaz(b['fiyat'])} |")
    return "\n".join(satirlar) + "\n\n_Fiyat değiştirmek için fiyatlar.json'u düzenle ve aşağıdaki düğmeye bas._"


# ------------------------------------------------------------------ ARAYÜZ
CSS = """
#canli img {object-fit: contain;}
.durum-kutusu {min-height: 120px;}
"""


def arayuz_kur(paket: C.ModelPaketi, canli: CanliKasa) -> gr.Blocks:
    def ekran_guncelle():
        ekran, kd, llm, bekliyor, fps, hata = canli.anlik()
        return (ekran, durum_html(kd, hata), fis_md(kd, paket.fiyatlar),
                llm_md(llm, bekliyor, kd), sistem_md(paket, canli.llm_bilgi, kd, fps))

    def fotograf_analiz(resim):
        if resim is None:
            return None, _kutu("#6b7280", "🖼️", "Önce bir fotoğraf yükle", []), "", ""
        kare = cv2.cvtColor(resim, cv2.COLOR_RGB2BGR)
        kd = C.tek_kare_analiz(paket, kare)
        cizim = cv2.cvtColor(C.ciz(kare, kd), cv2.COLOR_BGR2RGB)
        llm = L.llm_fis_olustur(kd.urunler, paket.fiyatlar) if kd.durum == C.ONAY else None
        return cizim, durum_html(kd), fis_md(kd, paket.fiyatlar), llm_md(llm, False, kd)

    def fiyatlari_yenile():
        if paket.yedek_mod:
            return fiyat_tablosu(paket) + "\n\n**Deneme modunda fiyat listesi sabittir.**"
        try:
            paket.fiyatlar = C.fiyatlari_yukle()
            return fiyat_tablosu(paket) + "\n\n✅ Yeniden yüklendi."
        except Exception as e:
            return fiyat_tablosu(paket) + f"\n\n❌ Hata: {e}"

    with gr.Blocks(title="Akıllı Kafeterya Kasası", delete_cache=(300, 300)) as demo:
        gr.Markdown("# 🍽️ Akıllı Kafeterya Kasası\n"
                    "YOLO26 ile yemek tespiti · el algılama · yerel LLM ile fiyatlama · internet gerekmez")
        with gr.Tab("Canlı Kasa"):
            with gr.Row():
                with gr.Column(scale=3):
                    canli_goruntu = gr.Image(show_label=False, interactive=False, format="jpeg", elem_id="canli")
                    sistem = gr.Markdown()
                with gr.Column(scale=2):
                    durum = gr.HTML(elem_classes="durum-kutusu")
                    fis = gr.Markdown()
                    llm_kutu = gr.Markdown()
                    yeni = gr.Button("🔄 Yeni müşteri / sıfırla")
            zamanlayici = gr.Timer(0.25)
            zamanlayici.tick(ekran_guncelle, outputs=[canli_goruntu, durum, fis, llm_kutu, sistem],
                             show_progress="hidden", concurrency_limit=1)
            yeni.click(canli.sifirla, show_progress="hidden")
        with gr.Tab("Fotoğraf Modu"):
            gr.Markdown("Kamera yoksa ya da bir test fotoğrafını denemek için kullan.")
            with gr.Row():
                foto = gr.Image(label="Tepsi fotoğrafı", type="numpy", sources=["upload", "clipboard"])
                foto_sonuc = gr.Image(label="Sonuç", interactive=False)
            foto_btn = gr.Button("Analiz et", variant="primary")
            with gr.Row():
                foto_durum = gr.HTML()
                foto_fis = gr.Markdown()
                foto_llm = gr.Markdown()
            foto_ciktilar = [foto_sonuc, foto_durum, foto_fis, foto_llm]
            foto_btn.click(fotograf_analiz, inputs=foto, outputs=foto_ciktilar)
            foto.upload(fotograf_analiz, inputs=foto, outputs=foto_ciktilar)
        with gr.Tab("Fiyat Listesi"):
            fiyat_kutu = gr.Markdown(fiyat_tablosu(paket))
            gr.Button("fiyatlar.json'u yeniden yükle").click(fiyatlari_yenile, outputs=fiyat_kutu)
    return demo


TEMA = gr.themes.Soft(primary_hue="green", font=["system-ui", "Segoe UI", "Arial", "sans-serif"],
                      font_mono=["Consolas", "monospace"])  # sistem yazı tipleri: internetten font inmez


def main():
    ap = argparse.ArgumentParser(description="Akıllı Kafeterya Kasası")
    ap.add_argument("--kaynak", default=None, help="kamera numarası ya da video dosyası (varsayılan: ayarlar.py)")
    ap.add_argument("--model", default=None, help="model dosyası (varsayılan: modeller/best.pt)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--tarayici-acma", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()
    paket = C.model_yukle(a.model)
    canli = CanliKasa(paket, a.kaynak).baslat()
    demo = arayuz_kur(paket, canli)
    demo.launch(server_name="127.0.0.1", server_port=a.port, inbrowser=not a.tarayici_acma,
                theme=TEMA, css=CSS)


if __name__ == "__main__":
    main()
