#!/usr/bin/env python3
"""
Production-ready YOLOv8 video testing script.
Requirements:
1. Load model from runs/detect/final_project_model.pt or best.pt.
2. User provides video path (default test_video.mp4).
3. Real-time inference with bboxes, names, and confidence.
4. Stats: FPS, Frame No, Total Detections.
5. Window title: "Weapon Detection System".
6. Automatic output: outputs/detected_video.mp4.
7. Final summary print matching requirements.
"""
import os
import sys
import time
from pathlib import Path
from collections import Counter

try:
    import cv2
except Exception as e:
    print('OpenCV is required (pip install opencv-python).', e)
    sys.exit(1)

# Attempt to import ultralytics and torch
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import torch
except Exception:
    torch = None

TARGET_CLASSES = {'knife', 'pistol', 'smartphone'}

MODEL_CANDIDATES = [Path('runs') / 'detect' / 'final_project_model.pt', Path('runs') / 'detect' / 'best.pt']
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_VIDEO = OUTPUT_DIR / 'detected_video.mp4'


def choose_device():
    # Use GPU if available (device=0) else CPU
    if torch is not None and torch.cuda.is_available():
        return 0
    return 'cpu'


def find_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None


def ask_video_path():
    """Ask user for video path, default to test_video.mp4."""
    try:
        inp = input('Enter path to input video (e.g., test_video.mp4): ').strip()
    except Exception:
        inp = ''
    return Path(inp) if inp else Path('test_video.mp4')


def safe_load_model(model_path, device):
    if YOLO is None:
        print('ultralytics package is required (pip install ultralytics).')
        sys.exit(1)
    try:
        model = YOLO(str(model_path))
        # Some ultralytics versions accept .to(device)
        try:
            if device != 'cpu':
                model.to(device)
        except Exception:
            pass
        return model
    except Exception as e:
        print(f'Error loading model {model_path}:', e)
        return None


def draw_detection(frame, xyxy, cls_name, conf, color=(0, 0, 255)):
    # xyxy: [x1, y1, x2, y2]
    x1, y1, x2, y2 = map(int, xyxy)
    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # Label
    label = f"{cls_name.upper()} {conf:.2f}"
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - h - 8), (x1 + w + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def process_results(results_list):
    """Extract detections from YOLOv8 Results list."""
    detections = []
    if not results_list:
        return detections
    
    # Process first result (single frame inference)
    res = results_list[0]
    if hasattr(res, 'boxes') and res.boxes is not None:
        for box in res.boxes:
            xy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            name = res.names.get(cls_id, str(cls_id))
            detections.append((xy, name, conf))
    return detections


def main():
    model_path = find_model()
    if model_path is None:
        print('No model found. Expected one of:')
        for p in MODEL_CANDIDATES:
            print(' -', p.resolve())
        sys.exit(1)

    device = choose_device()

    model = safe_load_model(model_path, device)
    if model is None:
        print('Failed to load model. Exiting.')
        sys.exit(1)

    video_path = ask_video_path()
    print('Model path used:', model_path.resolve())
    print('Video path:', video_path.resolve() if video_path.exists() else video_path)

    if not video_path.exists():
        print('Input video not found:', video_path)
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print('Unable to open video file (maybe corrupt):', video_path)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    frame_idx = 0
    total_detections = 0
    class_counts = Counter()
    fps_times = []
    window_name = 'Weapon Detection System'

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            t0 = time.time()

            # Run inference
            results = None
            try:
                # Standard YOLOv8 inference call
                results = model.predict(source=frame, device=device, conf=0.25, verbose=False)
            except Exception:
                try:
                    # Fallback call
                    results = model(frame)
                except Exception as e:
                    print(f'Inference error on frame {frame_idx}: {e}')
                    break

            detections = process_results(results)

            # Filter to target classes
            detections = [d for d in detections if str(d[1]).lower() in TARGET_CLASSES]

            # Draw detections
            for xy, name, conf in detections:
                draw_detection(frame, xy, name, conf)
                total_detections += 1
                class_counts[name.lower()] += 1

            # Overlay stats
            t1 = time.time()
            elapsed = t1 - t0
            fps_frame = 1.0 / elapsed if elapsed > 0 else 0.0
            fps_times.append(fps_frame)
            avg_fps = sum(fps_times) / len(fps_times) if fps_times else 0.0

            stats = [f'FPS: {avg_fps:.2f}', f'Frame: {frame_idx}', f'Total Detections: {total_detections}']
            for i, s in enumerate(stats):
                cv2.putText(frame, s, (10, 40 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Show per-class counts
            y_offset = 40 + len(stats) * 30 + 10
            for i, cls in enumerate(sorted(TARGET_CLASSES)):
                count = class_counts.get(cls, 0)
                cv2.putText(frame, f'{cls.capitalize()}: {count}', (10, y_offset + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow(window_name, frame)
            out_writer.write(frame)

            # Allow exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print('Interrupted by user')
    finally:
        cap.release()
        out_writer.release()
        cv2.destroyAllWindows()

    avg_fps_report = sum(fps_times) / len(fps_times) if fps_times else 0.0

    print('\n=====================================')
    print('VIDEO TEST COMPLETE')
    print('=====================================')
    print('Model Used:', str(model_path.resolve()))
    print('Video Processed:', str(video_path.resolve()))
    print('Total Frames:', frame_idx)
    print(f'Average FPS: {avg_fps_report:.2f}')
    print('Knife Detections:', class_counts.get('knife', 0))
    print('Pistol Detections:', class_counts.get('pistol', 0))
    print('Smartphone Detections:', class_counts.get('smartphone', 0))
    print('Output Video:', str(OUTPUT_VIDEO.resolve()))
    print('=====================================')


if __name__ == '__main__':
    main()
