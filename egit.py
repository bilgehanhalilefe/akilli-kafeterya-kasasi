"""
MODELİ KENDİ BİLGİSAYARINDA EĞİTİR (NVIDIA ekran kartıyla birkaç dakikada biter).

  python egit.py --veri "C:\\Users\\...\\kafeterya.v1i.yolov8"

--veri: Roboflow'dan "YOLOv8" biçiminde indirip zipten çıkardığın klasör (içinde data.yaml var).
Bitince en iyi model modeller/best.pt olarak kopyalanır; app.py doğrudan onu kullanır.
Ekran kartı çalışmazsa egitim_colab.ipynb ile Google Colab'da eğit.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import ayarlar as A
import cekirdek as C


def main():
    ap = argparse.ArgumentParser(description="YOLO26 eğitimi")
    ap.add_argument("--veri", required=True, help="Roboflow klasörü ya da data.yaml yolu")
    ap.add_argument("--model", default="yolo26s.pt", help="yolo26n.pt daha hızlı, yolo26s.pt daha doğru")
    ap.add_argument("--epok", type=int, default=100)
    ap.add_argument("--batch", type=int, default=-1, help="-1: ekran kartı belleğine göre otomatik")
    ap.add_argument("--boyut", type=int, default=A.GORUNTU_BOYUTU)
    ap.add_argument("--cihaz", default=None, help="0 (ekran kartı) ya da cpu")
    ap.add_argument("--grafik-yok", action="store_true", help="eğitim grafiklerini çizme")
    ap.add_argument("--sabir", type=int, default=30, help="bu kadar epok iyileşme olmazsa dur")
    ap.add_argument("--onbellek", action="store_true", help="fotoğrafları RAM'de tut (yavaş diskte hızlandırır)")
    a = ap.parse_args()

    import torch
    import yaml
    from ultralytics import YOLO

    yaml_yolu = C.veri_yaml_hazirla(a.veri)
    with open(yaml_yolu, encoding="utf-8") as f:
        veri = yaml.safe_load(f)
    print(f"Sınıflar: {veri['names']}")
    cihaz = a.cihaz if a.cihaz is not None else (0 if torch.cuda.is_available() else "cpu")
    if cihaz == "cpu":
        print("[UYARI] Ekran kartı (CUDA) görünmüyor; eğitim CPU'da çok yavaş olur.\n"
              "        README'deki 'Ekran kartını PyTorch'a tanıtma' adımına bak ya da Colab'ı kullan.")
    batch = a.batch if (a.batch > 0 or cihaz != "cpu") else 8

    model = YOLO(a.model)
    model.train(
        data=str(yaml_yolu), epochs=a.epok, imgsz=a.boyut, batch=batch, device=cihaz,
        patience=a.sabir,       # bu kadar epok iyileşme olmazsa erken durur
        cache="ram" if a.onbellek else False,
        flipud=0.5,             # tepeden çekimde ters çevirme de gerçekçi bir veri artırma
        degrees=10,             # tepsi biraz döndürülmüş konabilir
        project=str(A.KLASOR / "egitim"), name="kasa",
        workers=2, plots=not a.grafik_yok, seed=0,
    )
    kayit = Path(model.trainer.save_dir)
    en_iyi = kayit / "weights" / "best.pt"
    A.MODEL_YOLU.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(en_iyi, A.MODEL_YOLU)
    print(f"\n✅ Eğitim bitti. Grafikler: {kayit}\n✅ Model kopyalandı: {A.MODEL_YOLU}")

    if "test" in veri:
        m = YOLO(str(A.MODEL_YOLU)).val(data=str(yaml_yolu), split="test", imgsz=a.boyut, device=cihaz,
                                        plots=not a.grafik_yok, project=str(kayit), name="test_sonucu")
        print(f"\nTEST: mAP50 = {m.box.map50:.3f}   mAP50-95 = {m.box.map:.3f}")
    print("\nSıradaki adım: python app.py")


if __name__ == "__main__":  # Windows'ta bu satır şart (veri yükleyici süreçleri için)
    main()
