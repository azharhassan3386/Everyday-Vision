"""
Fine-tune on your own images.
  python train.py --epochs 100 --batch 8
Start from a pretrained model so you need far less data and time.
"""
import argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--base", default="yolov8x-oiv7.pt")
p.add_argument("--data", default="data.yaml")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--batch", type=int, default=8)
a = p.parse_args()

model = YOLO(a.base)
model.train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
    patience=20, augment=True, mosaic=1.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    fliplr=0.5, cos_lr=True, project="runs", name="everyday",
)
print("Best weights: runs/everyday/weights/best.pt")
print("Use them:  python app.py --weights runs/everyday/weights/best.pt")
