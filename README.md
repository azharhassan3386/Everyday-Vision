# Everyday Vision

Detects hundreds of everyday objects with YOLO, with optional voice output.

## Setup
    pip install -r requirements.txt

## Run
    python app.py --model oiv7 --source webcam          # 600 classes
    python app.py --model world --source photo.jpg      # custom vocabulary (edit classes.py)
    python app.py --model oiv7 --source webcam --voice  # press s to speak, l to listen

## Make it stronger
1. Put labeled images in datasets/ (label with Roboflow or CVAT, export YOLO format).
2. Edit data.yaml with your class names.
3. python train.py --epochs 100
4. python app.py --weights runs/everyday/weights/best.pt

## Tips
- Use a GPU (or free Colab/Kaggle). Use yolov8m/l if x is too slow.
- 100-300 varied photos per class beats any model tweak.
- Lower --imgsz (640) for speed, raise (1280) for small objects.
