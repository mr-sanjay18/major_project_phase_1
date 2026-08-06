"""train_yolo_weapon_yolov8.py

Train a custom YOLOv8 model for weapon detection using the generated YOLO dataset.

Requirements covered:
- Uses the generated data.yaml
- Model: yolov8n.pt
- epochs=100, imgsz=640, batch=8, device=0
- Saves outputs under runs/detect/weapon_training/
- Displays training progress (Ultralytics prints epoch-by-epoch)
- After training prints Precision, Recall, mAP50, mAP50-95
- Copies best.pt to runs/detect/best.pt
- Runs validation and attempts to generate confusion matrix + training plots
- Reports total training time

Run:
    python train_yolo_weapon_yolov8.py
"""

import os
import shutil
import time

import torch
from ultralytics import YOLO


DATA_YAML = r"C:/Users/Admin/Downloads/dataset_weapon_yolo/data.yaml"
PRETRAINED_WEIGHTS = "yolov8n.pt"

# Force outputs to be located under runs/detect/...
PROJECT_DIR = "runs/detect"
RUN_NAME = "weapon_training"

# Training hyperparameters (as requested)
EPOCHS = 100
IMGSZ = 640
BATCH = 8
DEVICE = 0


def _get_run_weights_best_pt(project: str, name: str) -> str:
    """Return the best.pt path created by Ultralytics for a given run."""
    return os.path.join(project, name, "weights", "best.pt")


def _safe_copy_best_pt(src: str, dst: str) -> None:
    """Copy best.pt to a fixed destination path if it exists."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Best weights not found at: {src}")
    shutil.copy2(src, dst)


def _print_metrics(metrics: dict) -> None:
    """Print a metrics dict in a stable, readable format."""
    precision = metrics.get("precision")
    recall = metrics.get("recall")
    map50 = metrics.get("mAP50")
    map50_95 = metrics.get("mAP50-95")

    # Keep printing even if some keys are missing (avoid crashing after training)
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"mAP50: {map50}")
    print(f"mAP50-95: {map50_95}")


def main() -> None:
    # ---- Environment / sanity checks ----
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"data.yaml not found at: {DATA_YAML}")

    # Helpful info for debugging device selection
    print("\n[INFO] CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("[INFO] GPU name:", torch.cuda.get_device_name(DEVICE))

    # ---- Load pretrained model ----
    # Ultralytics will automatically replace the head for the dataset's classes.
    model = YOLO(PRETRAINED_WEIGHTS)

    # ---- Train with wall-clock timing ----
    start_time = time.perf_counter()
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=(DEVICE if torch.cuda.is_available() else "cpu"),
        project=PROJECT_DIR,
        name=RUN_NAME,
        # Generate graphs and confusion matrix where supported
        plots=True,
        # Ensure validation runs (to populate metrics)
        val=True,
    )
    end_time = time.perf_counter()

    total_minutes = (end_time - start_time) / 60.0

    # ---- Locate and copy best weights ----
    best_src = _get_run_weights_best_pt(PROJECT_DIR, RUN_NAME)
    best_dst = os.path.join(PROJECT_DIR, "best.pt")
    _safe_copy_best_pt(best_src, best_dst)

    # ---- Validate and print metrics ----
    # Validation uses the trained model; this call also helps generate confusion matrix + plots.
    best_model = YOLO(best_src)

    # We rely on Ultralytics to compute and export evaluation artifacts.
    # 'plots=True' typically produces PR/F1/confusion matrix/training plots.
    val_results = best_model.val(data=DATA_YAML, plots=True)

    # Ultralytics returns a list-like object or a results object depending on version.
    # We'll robustly attempt to read metrics from val_results.
    metrics = {}
    try:
        # Many Ultralytics versions store metrics in val_results[0].box.metrics
        if isinstance(val_results, (list, tuple)) and len(val_results) > 0:
            box_metrics = getattr(val_results[0], "box", None)
            if box_metrics is not None and hasattr(box_metrics, "metrics"):
                metrics_arr = box_metrics.metrics  # tensor-like
                # Standard layout: [precision, recall, mAP50, mAP50-95]
                # Avoid crashing if structure differs.
                if isinstance(metrics_arr, (list, tuple)) and len(metrics_arr) >= 4:
                    metrics = {
                        "precision": metrics_arr[0],
                        "recall": metrics_arr[1],
                        "mAP50": metrics_arr[2],
                        "mAP50-95": metrics_arr[3],
                    }
            # Fallback to known attribute names when present
            if not metrics:
                for key in ("precision", "recall", "mAP50", "mAP50-95"):
                    if hasattr(val_results[0], key):
                        metrics[key] = getattr(val_results[0], key)
        else:
            # Attempt dict-like access as a fallback
            if hasattr(val_results, "results_dict"):
                metrics = val_results.results_dict
    except Exception:
        # Metrics extraction is best-effort; training completion should still be usable.
        metrics = {}

    print("\nTraining Completed Successfully")
    print(f"Training Time: {total_minutes:.2f} minutes")

    if metrics:
        _print_metrics(metrics)
    else:
        # If extraction failed, print a note rather than failing.
        print("Precision/Recall/mAP metrics could not be extracted programmatically for this Ultralytics version.")
        print("They are still available in the run artifacts under:")
        print(f"  {os.path.join(PROJECT_DIR, RUN_NAME)}")

    print(f"Best Model Saved At: {best_dst}")
    print("\n[INFO] Outputs are saved under:")
    print(f"  {os.path.join(PROJECT_DIR, RUN_NAME)}")


if __name__ == "__main__":
    main()

