# Kamera Tabanlı Akıllı Kafeterya Kasası

Kasaya konan yemek tepsisini tepeden bakan bir USB kamera görür, yemekleri tanır, güvenlik kurallarıyla denetler ve fişi **internetsiz çalışan yerel bir dil modeliyle** hazırlar. Tutarı her zaman program yeniden hesaplar; dil modeli yanılsa bile müşteriye yanlış fiş gitmez.

İskenderun Teknik Üniversitesi, Bilgisayar Mühendisliği bitirme projesi (2026–2027 Güz).
Hazırlayan: Halil Efe BİLGEHAN · Danışman: Dr. Öğr. Üyesi Kadir TOHMA

- Rapor: [docs/Bitirme_Final_Rapor.pdf](docs/Bitirme_Final_Rapor.pdf)
- Demo videosu (67 sn): [docs/Akilli_Kasa_Demo.mp4](docs/Akilli_Kasa_Demo.mp4)

## Nasıl çalışır

```
USB kamera → YOLO26s (6 yemek kategorisi + el) → Güvenlik kuralları K1–K6
          → Yerel LLM (Qwen3.5 2B) JSON fiş yazar → Program tutarı doğrular → Kasa ekranı
```

| Kategori | Örnek | Fiyat (örnek) |
| --- | --- | --- |
| Çorba | tüm çorbalar | 45 TL |
| Ana Yemek | et, tavuk, köfte, sebze yemekleri | 90 TL |
| Pilav / Makarna | pilav, bulgur, makarna | 40 TL |
| Yan Ürün | salata, yoğurt, cacık, tatlı | 30 TL |
| Ekmek | ekmek | 5 TL |
| İçecek | su, ayran | 15 TL |
| El | güvenlik için, fiyatı yok | – |

Fiyatlar `fiyatlar.json` dosyasındadır.

### Güvenlik kuralları

| Kural | Koşul | Tepki |
| --- | --- | --- |
| K1 El | Tepsi alanında el görülür | Fiyat gizlenir; 5 sn sürerse kasiyer onayı |
| K2 Kamera | Görüntü karanlık ya da düz ve bulanık | Kamera uyarısı |
| K3 Sabitlik | Aynı ürünler art arda 8 karede görülmeli | Ancak o zaman fiyat kesinleşir |
| K4 Güven | Bir yemeğin güveni 0,50'nin altında | Kasiyer onayı |
| K5 Şüpheli nesne | Tanımlı şüpheli sınıf (ör. peçete) tepside | Kasiyer onayı |
| K6 Tanınmayan ürün | YOLOE-26L bir tabak/yiyecek görüyor, YOLO26s orada ürün bulmuyor | Kasiyer onayı |

## Sonuçlar

| Test | Sonuç |
| --- | --- |
| Ev testi, 21 normal tepsi | 21/21 doğru tutar, 0 gereksiz uyarı |
| Ev testi, 17 gizleme denemesi | 15/17 yakalandı (%88,2) |
| Ev testi, 8 boş tepsi | 8/8 doğru |
| Gerçek yurt testi, 10 tepsi | mAP50 0,881 · 2 doğru, 4 kasiyere, 4 yanlış tutar |
| Yerel LLM, 22 fiş | 12 doğru; 10 hatanın 10'u program tarafından düzeltildi |
| Hız | Görüntü başına 181 ms (K6 dahil), LLM fişi ortalama 4,4 sn |

Gerçek yurt tepsilerinde sistem henüz kasiyer gözetimi olmadan kullanıma hazır değildir; ayrıntılar rapordadır.

## Kullanılan teknolojiler

Python 3.12 · PyTorch 2.11 (CUDA 12.8) · Ultralytics 8.4 (YOLO26s, YOLOE-26L) · Ollama + Qwen3.5 2B · Gradio 6 · OpenCV

Eğitim verisi: UNIMIB2016 (993 tepsi), Tepsi Analiz (226), kendi kasa düzeneğim (196) ve yurt yemekhanesi (49) – toplam 1.464 fotoğraf. Veri setleri boyutları nedeniyle depoya eklenmedi; hazır setler Roboflow Universe'te CC BY 4.0 lisansıyla bulunur.

## Kurulum ve çalıştırma (Windows, NVIDIA ekran kartı)

1. Python 3.12'yi kurun.
2. `1_kurulum.bat` dosyasını bir kez çalıştırın: Ollama'yı, `qwen3.5:2b` modelini, Python ortamını ve kütüphaneleri kurar (internet gerekir, 15–30 dk).
3. `KASAYI_AC.bat` ile kasayı açın. Arayüz tarayıcıda `http://127.0.0.1:7860` adresinde açılır; bundan sonra internet gerekmez.

Kamera numarası, eşikler ve LLM modeli `ayarlar.py` dosyasından değiştirilir. Eğitilmiş model `modeller/best.pt` dosyasıdır. K6 için `yoloe-26l-seg.pt` ilk çalıştırmada Ultralytics tarafından indirilir.

## Dosyalar

| Dosya | Görevi |
| --- | --- |
| `app.py` | Gradio kasa ekranı: kamera akışı, durum, fiş, uyarı kayıtları |
| `cekirdek.py` | Tespit, K1–K6 kuralları, durum makinesi, fiş hesabı |
| `llm.py` | Qwen3.5'ten JSON fiş ister ve programın hesabıyla karşılaştırır |
| `ayarlar.py`, `fiyatlar.json` | Ayarlar ve fiyatlar |
| `veri_topla.py`, `on_etiket.py` | Kasa kamerasıyla fotoğraf çekme, YOLOE ile etiket önerisi |
| `unimib_hazirla.py`, `tepsi_hazirla.py`, `veri_hazirla.py` | Hazır veri setlerini kategorilere eşleme, veri seti kurma |
| `egit.py` | YOLO26s eğitimi |
| `degerlendir.py`, `test_olc.py` | Kasa düzeyinde sonuçlar ve mAP ölçümü |

## Lisans notu

Proje Ultralytics YOLO (AGPL-3.0) kullanır; bu kodu ticari bir üründe kullanacak olanlar AGPL-3.0 koşullarına uymalı ya da Ultralytics'ten kurumsal lisans almalıdır.
