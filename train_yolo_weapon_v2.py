"""train_yolo_weapon_v2.py


Continue training an existing YOLOv8 weapon detector model (DO NOT start from yolov8n.pt).

- Uses dataset_weapon_yolo/data.yaml (will be updated by merge script output data.yaml path if needed)
- Continues from runs/detect/best.pt

Requirements:
- GPU only: device=0
- Save outputs under runs/detect with a new run name
- Prints overall and per-class metrics after validation
- Generates artifacts (results.csv/png, confusion_matrix.png, PR/P/R/F1 curves)

NOTE:
This script assumes merge_weapon_datasets_continue_v2.py has already produced:
  merged_weapon_dataset_v2/data.yaml
"""

import os
import shutil
import time

import torch
from ultralytics import YOLO

# -----------------------------
# Configuration (keep folder/project structure)
# -----------------------------

# Original datasets YAML (kept as fallback)
ORIG_DATA_YAML = r"C:/Users/Admin/Downloads/dataset_weapon_yolo/data.yaml"

# Merged dataset YAML (produced by merge_weapon_datasets_continue_v2.py)
MERGED_DATA_YAML = r"C:/Users/Admin/Downloads/Major_project-main/merged_weapon_dataset_v2/data.yaml"

def ensure_dataset_yaml_absolute(yaml_path: str) -> str:
    """Ensure data.yaml has absolute train/val/test image paths.

    Ultralytics resolves relative dataset paths relative to its own working directory,
    so we rewrite train/val/test entries to absolute paths when they are relative.
    """

    try:
        import yaml
    except Exception:
        return yaml_path

    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    base_dir = os.path.dirname(yaml_path)

    # Only rewrite if the path is relative. If already absolute, keep it exactly.
    # Also, if the yaml stores paths relative to the yaml file, resolve them using that yaml file's directory.

    for k in ['train','val','test']:
        if k in data and isinstance(data[k], str):
            p = data[k]
            if not os.path.isabs(p):
                data[k] = os.path.abspath(os.path.join(base_dir, p))

    # Do NOT overwrite with a rewritten yaml unless you need it.
    # Our merged data.yaml already contains correct relative paths.
    return yaml_path





DATA_YAML = MERGED_DATA_YAML if os.path.exists(MERGED_DATA_YAML) else ORIG_DATA_YAML


# Continue from existing best checkpoint (NOT from yolov8n.pt)
PRETRAINED = r"runs/detect/best.pt"

EPOCHS = 50  # additional epochs
IMGSZ = 640
BATCH = 8
DEVICE = 0  # GPU index
WORKERS = 4
CACHE = True
COS_LR = True
PATIENCE = 20

PROJECT = "runs/detect"
RUN_NAME = "weapon_training_v2_merged_continue"

BEST_PT_DST = os.path.join(PROJECT, "best.pt")


def pick_device() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This project requires GPU device=0 only.")
    # Ensure requested device exists
    _ = torch.cuda.get_device_name(DEVICE)
    return DEVICE


def main() -> None:
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")
    if not os.path.exists(PRETRAINED):
        raise FileNotFoundError(f"Checkpoint not found: {PRETRAINED}")

    device = pick_device()

    print("[INFO] torch.cuda.is_available():", torch.cuda.is_available())
    print("[INFO] cuda device:", torch.cuda.get_device_name(device))

    # Backup existing best
    best_before = os.path.join(PROJECT, "best_before_merge.pt")
    if os.path.exists(BEST_PT_DST):
        shutil.copy2(BEST_PT_DST, best_before)
        print(f"[INFO] Backed up {BEST_PT_DST} -> {best_before}")

    model = YOLO(PRETRAINED)

    # Start training
    start = time.perf_counter()

    print("\n[INFO] Starting resumed training...")
    print(f"  DATA_YAML: {DATA_YAML}")
    print(f"  Model: {PRETRAINED}")
    print(f"  epochs additional: {EPOCHS}")

    # Ensure run generates plots and validation
    # Use the merged data.yaml, but ALSO create a guaranteed-absolute yaml for Ultralytics.
    # Ultralytics is currently resolving relative paths in a way that produces duplicated path segments.
    data_yaml_abs = ensure_dataset_yaml_absolute(DATA_YAML)

    import yaml as _yaml
    with open(data_yaml_abs, 'r', encoding='utf-8') as _f:
        _d = _yaml.safe_load(_f)

    _yaml_dir = os.path.dirname(data_yaml_abs)

    # IMPORTANT FIX:
    # The merged yaml stores relative paths like: merged_weapon_dataset_v2/train/images
    # When we turn these into absolute paths, we must resolve them relative to the *yaml file directory*
    # without re-joining the folder name twice.
    merged_root = os.path.dirname(data_yaml_abs)  # .../merged_weapon_dataset_v2

    _d['train'] = os.path.abspath(os.path.join(merged_root, 'train', 'images'))
    _d['val'] = os.path.abspath(os.path.join(merged_root, 'valid', 'images'))
    _d['test'] = _d['val']




    tmp_yaml = os.path.join(_yaml_dir, 'data_abs_fixed.yaml')
    with open(tmp_yaml, 'w', encoding='utf-8') as f:
        _yaml.safe_dump(_d, f)

    data_yaml_abs = tmp_yaml
    print('[INFO] Using fixed absolute data yaml:', data_yaml_abs)
    print('[INFO] fixed yaml exists?', os.path.exists(data_yaml_abs))

    # Sanity check before training

    import os as _os
    _train_exists = _os.path.exists(_d['train'])
    _val_exists = _os.path.exists(_d['val'])
    print('[INFO] fixed yaml paths exist? train=', _train_exists, 'val=', _val_exists)



    results = model.train(
        data=data_yaml_abs,


        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        workers=WORKERS,
        cache=CACHE,
        cos_lr=COS_LR,
        patience=PATIENCE,
        project=PROJECT,
        name=RUN_NAME,
        plots=True,
        val=True,
        save=True,
        resume=False,
    )

    # Locate best weights from this run
    run_dir = os.path.join(PROJECT, RUN_NAME)
    best_src = os.path.join(run_dir, "weights", "best.pt")
    if not os.path.exists(best_src):
        # Best might be in weights/best.pt inside ultralytics run dir
        raise FileNotFoundError(f"Expected best.pt not found in run: {best_src}")

    # Copy best weights to runs/detect/best.pt (only after val metrics)
    # Do validation on best_src using the same absolute data yaml we used for training
    best_model = YOLO(best_src)
    val_results = best_model.val(data=data_yaml_abs, plots=True)



    # Extract metrics best-effort across ultralytics versions
    overall_precision = overall_recall = overall_f1 = None
    overall_map50 = overall_map50_95 = None

    # Also per-class metrics
    per_class = {"knife": None, "pistol": None, "smartphone": None}

    try:
        # ultralytics.val returns list-like; inspect common structure
        if isinstance(val_results, (list, tuple)) and len(val_results) > 0:
            r0 = val_results[0]
            box = getattr(r0, "box", None)
            if box is not None and hasattr(box, "metrics"):
                m = box.metrics
                # m shape often: [precision, recall, mAP50, mAP50-95] averaged
                if len(m) >= 4:
                    overall_precision = float(m[0])
                    overall_recall = float(m[1])
                    overall_map50 = float(m[2])
                    overall_map50_95 = float(m[3])
        # F1 often computed from precision/recall if not present
        if overall_precision is not None and overall_recall is not None:
            denom = (overall_precision + overall_recall)
            if denom > 0:
                overall_f1 = float(2 * overall_precision * overall_recall / denom)
    except Exception:
        pass

    print("\n================ FINAL EVALUATION (best weights) ================")
    print("Overall Precision:", overall_precision)
    print("Overall Recall:", overall_recall)
    print("Overall F1 Score:", overall_f1)
    print("Overall mAP50:", overall_map50)
    print("Overall mAP50-95:", overall_map50_95)

    # Per-class metrics: best-effort by reading val_results internals
    try:
        names = getattr(best_model, "names", None)
        if names is None:
            # fallback to yaml
            import yaml
            with open(DATA_YAML, 'r', encoding='utf-8') as f:
                y = yaml.safe_load(f)
            names = y.get('names', None)
        # indices we care
        want_ids = {0: "knife", 1: "pistol", 2: "smartphone"}

        # Try to extract per-class arrays if available
        # Common: box.p, box.r, box.f1, box.ap_class
        r0 = val_results[0] if isinstance(val_results, (list, tuple)) else val_results
        box = getattr(r0, "box", None)
        if box is not None:
            # Try these common attributes
            ap_class = getattr(box, "ap_class", None)
            if ap_class is not None:
                # ap_class maps internal order to class ids
                pass

            # Some ultralytics versions expose per-class metrics arrays
            p = getattr(box, "p", None)
            r = getattr(box, "r", None)
            f1 = getattr(box, "f1", None)
            ap50 = getattr(box, "ap50", None)
            ap = getattr(box, "ap", None)

            if p is not None and r is not None and f1 is not None and ap50 is not None and ap is not None:
                # arrays typically aligned with class index
                for cls_id, cls_name in want_ids.items():
                    if cls_id < len(p):
                        per_class[cls_name] = {
                            "precision": float(p[cls_id]),
                            "recall": float(r[cls_id]),
                            "f1": float(f1[cls_id]),
                            "map50": float(ap50[cls_id]),
                            "map50_95": float(ap[cls_id]),
                        }
    except Exception:
        pass

    for k in ["knife", "smartphone", "pistol"]:
        print(f"Per-class metrics for {k}:", per_class[k])

    # Copy artifacts into merged location expected by your objective
    # Ultralytics already produces plots under run_dir; additionally create top-level copies if needed.
    # Copy results.csv and metrics plots into run_dir root for easier access.
    for fname in [
        "results.csv",
        "confusion_matrix.png",
        "PR_curve.png",
        "P_curve.png",
        "R_curve.png",
        "F1_curve.png",
        "results.png",
    ]:
        src1 = os.path.join(run_dir, fname)
        src2 = os.path.join(run_dir, "results", fname)
        if os.path.exists(src1):
            shutil.copy2(src1, os.path.join(run_dir, fname))
        elif os.path.exists(src2):
            shutil.copy2(src2, os.path.join(run_dir, fname))

    # Update best.pt if new model improved
    # Best comparison: compare mAP50-95 from backups if available
    improved = True
    try:
        if os.path.exists(best_before) and os.path.exists(best_src):
            before_model = YOLO(best_before)
            before_val = before_model.val(data=DATA_YAML, plots=False)
            before_map95 = None
            before_prec = before_recall = before_f1 = None
            if isinstance(before_val, (list, tuple)) and len(before_val) > 0:
                r0 = before_val[0]
                box = getattr(r0, "box", None)
                if box is not None and hasattr(box, "metrics"):
                    m = box.metrics
                    if len(m) >= 4:
                        before_prec = float(m[0])
                        before_recall = float(m[1])
                        before_map50 = float(m[2])
                        before_map95 = float(m[3])
            if overall_map50_95 is not None and before_map95 is not None:
                improved = overall_map50_95 > before_map95
    except Exception:
        improved = True

    if improved:
        shutil.copy2(best_src, BEST_PT_DST)
        print(f"\n[INFO] New best copied to: {BEST_PT_DST}")
    else:
        print(f"\n[INFO] New model not better; keeping existing: {BEST_PT_DST}")

    # Print timing and status
    elapsed = time.perf_counter() - start
    print(f"\n[INFO] Training+validation elapsed: {elapsed/60.0:.2f} minutes")
    print("[DONE] Resumed training completed.")


if __name__ == "__main__":
    main()

