from ultralytics import YOLO

# Use the final model checkpoint for consistency across tests.
model = YOLO("runs/detect/runs/detect/weapon_training_v2_merged_continue-6/weights/best.pt")
print("MODEL LOADED:", getattr(model, "ckpt_path", "unknown"))
print("CLASS NAMES:", model.names)

import time
import torch
import cv2

# Settings (inference-only)
imgsz = 416
conf = 0.45
device = 0
warmup_frames = 10
measure_frames = 30

model_ckpt = getattr(model, 'ckpt_path', None)
if model_ckpt is None:
    model_ckpt = str(getattr(model, 'model', 'unknown'))
print('Using model path:', model_ckpt)
print('Class names:', model.names)
print('torch version:', torch.__version__)
print('torch cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('torch gpu device 0:', torch.cuda.get_device_name(0))
else:
    print('torch gpu device 0: N/A')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit('Webcam could not be opened (cv2.VideoCapture(0) failed).')

# Read a frame to report resolution
ret, frame = cap.read()
if not ret:
    cap.release()
    raise SystemExit('Webcam returned no frame.')

h, w = frame.shape[:2]
print(f'Webcam frame size: {w}x{h}')

# Warmup
for _ in range(warmup_frames):
    _ = model.predict(frame, conf=conf, device=device, imgsz=imgsz, verbose=False)

# Measurement
t_start = time.time()
frames_done = 0
for _ in range(measure_frames):
    ret, frame = cap.read()
    if not ret:
        break

    t0 = time.time()
    results = model.predict(frame, conf=conf, device=device, imgsz=imgsz, verbose=False)
    t1 = time.time()

    frames_done += 1

# Postprocess timing (approx: drawing cost) is not separable in Ultralytics here;
# this script focuses on end-to-end FPS.
fps = frames_done / max(1e-9, (time.time() - t_start))
print(f'End-to-end FPS (measured): {fps:.2f} | imgsz={imgsz} conf={conf} device={device} | frames={frames_done}')

# Show live detections using the same settings
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=conf, device=device, imgsz=imgsz, verbose=False)

    # Draw
    for r in results:
        if not hasattr(r, 'boxes') or r.boxes is None:
            continue
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls[0])
            cls_name = r.names.get(cls_id, str(cls_id))
            conf_score = float(box.conf[0])

            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{cls_name} {conf_score:.2f}', (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow('Weapon Detection Demo', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



