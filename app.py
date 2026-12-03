"""
Main app.
  python app.py --source webcam                          # live, fast
  python app.py --source webcam --record                 # saves output.mp4 (real speed)
  python app.py --source myvideo.mp4 --model coco --size l --record
  python app.py --source myvideo.mp4 --record --no-show  # faster, no window
  python app.py --source photo.jpg
  python app.py --source webcam --device 0               # force NVIDIA GPU
  python app.py --source webcam --device cpu             # force CPU
Keys (window): q = quit, s = speak what is visible, l = listen for "what do you see"
"""
import argparse
import time
import cv2
from detector import Detector


def draw(frame, boxes):
    for x1, y1, x2, y2, label, conf in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        text = f"{label} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - h - 8), (x1 + w + 4, y1), (0, 200, 0), -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


def run_image(det, path):
    img = cv2.imread(path)
    if img is None:
        print("Could not read image:", path)
        return
    boxes, names = det.detect(img)
    print("Detected:", names)
    cv2.imwrite("output.jpg", draw(img, boxes))
    print("Saved output.jpg")


def make_writer(path, fps, frame):
    h, w = frame.shape[:2]
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


def run_stream(det, source, voice, skip, record, show):
    if voice:
        import voice as v

    is_file = source != "webcam"
    cap = cv2.VideoCapture(source if is_file else 0)
    if not cap.isOpened():
        print("Could not open source:", source)
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
    fixed_fps = src_fps if src_fps and src_fps > 1 else None  # known for video files

    writer, pending = None, []   # for webcam we measure real FPS first, then write
    t_start = time.time()
    boxes, names, i = [], [], 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        if i % skip == 0:
            boxes, names = det.detect(frame)
        i += 1
        frame = draw(frame, boxes)

        if record:
            if writer is None and fixed_fps:
                writer = make_writer("output.mp4", fixed_fps, frame)
            if writer is not None:
                writer.write(frame)
            else:                        # webcam: collect 30 frames, measure FPS
                pending.append(frame.copy())
                if len(pending) >= 30:
                    fps = len(pending) / (time.time() - t_start)
                    writer = make_writer("output.mp4", max(1.0, fps), pending[0])
                    for f in pending:
                        writer.write(f)
                    pending = []
                    print(f"Recording at measured {fps:.1f} FPS")

        if is_file and i % 100 == 0:
            print(f"Frame {i}/{total}" if total else f"Frame {i}")

        if show:
            cv2.imshow("Everyday Vision (q quit, s speak, l listen)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if voice and k == ord("s"):
                v.speak(v.describe(names))
            if voice and k == ord("l"):
                if "what" in v.listen():
                    v.speak(v.describe(names))

    if record and writer is None and pending:   # stopped before 30 frames
        fps = len(pending) / max(0.001, time.time() - t_start)
        writer = make_writer("output.mp4", max(1.0, fps), pending[0])
        for f in pending:
            writer.write(f)
    cap.release()
    if writer:
        writer.release()
        print("Saved output.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="oiv7", choices=["coco", "oiv7", "world"])
    p.add_argument("--size", default="n", choices=["n", "s", "m", "l", "x"],
                   help="n=fastest, x=most accurate")
    p.add_argument("--weights", help="path to your fine-tuned .pt file")
    p.add_argument("--source", default="webcam", help="webcam | video file | image")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--skip", type=int, default=None,
                   help="detect every Nth frame (default: 3 webcam, 1 video file)")
    p.add_argument("--device", default=None, help="0 = NVIDIA GPU, cpu = CPU, default = auto")
    p.add_argument("--record", action="store_true", help="save video to output.mp4")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    p.add_argument("--voice", action="store_true")
    a = p.parse_args()

    det = Detector(a.model, a.weights, a.conf, a.imgsz, a.size, a.device)
    if a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        run_image(det, a.source)
    else:
        skip = a.skip if a.skip else (3 if a.source == "webcam" else 1)
        run_stream(det, a.source, a.voice, max(1, skip), a.record, not a.no_show)