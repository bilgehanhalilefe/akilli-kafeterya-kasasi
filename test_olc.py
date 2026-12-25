"""Modeli ayrılmış test bölümünde ölçer (mAP).  Kullanım: python test_olc.py test_yurt"""
import sys
from pathlib import Path

import ayarlar as A


def main():
    bolum = sys.argv[1] if len(sys.argv) > 1 else "test_yurt"
    model_yolu = sys.argv[2] if len(sys.argv) > 2 else str(A.MODEL_YOLU)
    kok = A.KLASOR / "veri_seti"
    names = ["corba", "ana_yemek", "pilav_makarna", "yan_urun", "ekmek", "icecek", "el"]
    yaml_yolu = kok / f"data_{bolum}.yaml"
    yaml_yolu.write_text(f"path: {kok.as_posix()}\ntrain: train/images\nval: {bolum}/images\nnames: {names}\n",
                         encoding="utf-8")
    from ultralytics import YOLO

    m = YOLO(model_yolu).val(data=str(yaml_yolu), split="val", plots=True, workers=0,
                                    project=str(A.KLASOR / "degerlendirme"), name=bolum, exist_ok=True)
    print(f"\n[{Path(model_yolu).name}] {bolum.upper()}: mAP50 = {m.box.map50:.3f}   mAP50-95 = {m.box.map:.3f}")


if __name__ == "__main__":  # Windows için şart
    main()
