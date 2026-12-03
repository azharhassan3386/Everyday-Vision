"""Model loading and detection logic."""
from ultralytics import YOLO
from classes import DAILY_LIFE_CLASSES


def weights_for(name, size):
    if name == "coco":
        return f"yolov8{size}.pt"            # 80 classes
    if name == "oiv7":
        return f"yolov8{size}-oiv7.pt"       # 600 classes
    if name == "world":
        size = "s" if size == "n" else size  # world models start at size s
        return f"yolov8{size}-worldv2.pt"    # open vocabulary
    raise ValueError("model must be coco, oiv7 or world")


class Detector:
    def __init__(self, name="oiv7", weights=None, conf=0.3, imgsz=640, size="n",
                 device=None):
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.model = YOLO(weights or weights_for(name, size))
        if name == "world" and not weights:
            self.model.set_classes(DAILY_LIFE_CLASSES)

    def detect(self, frame):
        """Returns (list of (x1, y1, x2, y2, label, conf), sorted unique names)."""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                               device=self.device, verbose=False)[0]
        boxes = []
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            boxes.append((x1, y1, x2, y2, self.model.names[int(b.cls)], float(b.conf)))
        names = sorted({b[4] for b in boxes})
        return boxes, names