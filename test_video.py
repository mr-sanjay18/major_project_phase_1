"""Video Testing for final YOLOv8 model.

- Loads runs/detect/final_project_model.pt
- Runs detection on a video file
- Draws bounding boxes + class name + confidence
- Prints detections continuously
- Saves annotated output video automatically

Project classes:
  0 = knife
  1 = pistol
  2 = smartphone
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


CLASS_NAMES = {0: "knife", 1: "pistol", 2: "smartphone"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument(
        "--model",
        default="runs/detect/final_project_model.pt",
        help="Path to final_project_model.pt",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--save-dir", default="runs/detect/test_outputs/videos")
    ap.add_argument("--imgsz", type=int, default=640)
    return ap.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = out_dir / f"{video_path.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frame_idx = 0
    print(f"[INFO] Processing video: {video_path}")
    print(f"[INFO] Output: {out_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            # YOLO expects RGB; model.predict handles internally but frame is BGR.
            # Using results = model.predict(frame, ...) is fine.
            results = model.predict(
                source=frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                save=False,
                verbose=False,
            )

            r = results[0]
            boxes = getattr(r, "boxes", None)
            if boxes is not None and boxes.cls is not None and len(boxes.cls) > 0:
                cls_ids = boxes.cls.tolist()
                confs = boxes.conf.tolist()
                for i, cls_id in enumerate(cls_ids):
                    name = CLASS_NAMES.get(int(cls_id), str(int(cls_id)))
                    print(f"[FRAME {frame_idx}] {name} conf={confs[i]:.4f}")
            else:
                print(f"[FRAME {frame_idx}] No detections")

            annotated = r.plot()  # numpy image (BGR)
            writer.write(annotated)

    finally:
        cap.release()
        writer.release()

    print(f"[DONE] Saved annotated video to: {out_path}")


if __name__ == "__main__":
    main()

