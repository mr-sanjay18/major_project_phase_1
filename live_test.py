from ultralytics import YOLO

model = YOLO(r"runs/detect/runs/detect/weapon_training_v2_merged_continue-6/weights/best.pt")

print("MODEL LOADED:", model.ckpt_path)
print("CLASSES:", model.names)

model.predict(
    source=0,
    show=True,
    save=True,
    conf=0.5,
    device=0
)