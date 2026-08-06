"""Quick validation/report for the final YOLO model.

Loads runs/detect/final_project_model.pt and evaluates on the merged dataset.

This script attempts to handle Ultralytics path-resolution quirks by rewriting
train/val/test entries to absolute paths if needed.

Prints:
- Precision
- Recall
- F1 Score
- mAP50
- mAP50-95
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs" / "detect" / "final_project_model.pt"
DATA_YAML = ROOT / "merged_weapon_dataset_v2" / "data.yaml"


def _rewrite_data_yaml_to_absolute(in_yaml: Path) -> Path:
    """Return a rewritten yaml with absolute train/val/test image dirs.

    Important: the existing merged data.yaml stores paths relative to the repo root,
    e.g. "merged_weapon_dataset_v2/valid/images".

    Ultralytics may incorrectly re-prefix dataset roots, so we directly
    write absolute paths computed from the repo root.
    """
    import yaml

    with in_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Repo root is parent of this script
    repo_root = ROOT

    for k in ("train", "val", "test"):
        v = data.get(k)
        if isinstance(v, str) and not os.path.isabs(v):
            data[k] = str((repo_root / v).resolve())

    out_yaml = ROOT / "merged_weapon_dataset_v2" / "data_abs_fixed_for_validation.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return out_yaml



def _best_effort_metrics_from_val_results(results) -> dict:
    precision = recall = map50 = map50_95 = f1 = None
    try:
        # Ultralytics returns DetMetrics with results_dict
        results_dict = getattr(results, "results_dict", None)
        if isinstance(results_dict, dict):
            precision = float(results_dict.get("metrics/precision(B)")) if results_dict.get("metrics/precision(B)") is not None else None
            recall = float(results_dict.get("metrics/recall(B)")) if results_dict.get("metrics/recall(B)") is not None else None
            map50 = float(results_dict.get("metrics/mAP50(B)")) if results_dict.get("metrics/mAP50(B)") is not None else None
            map50_95 = float(results_dict.get("metrics/mAP50-95(B)")) if results_dict.get("metrics/mAP50-95(B)") is not None else None

        # Secondary fallback: box.metrics
        if precision is None or recall is None or map50 is None or map50_95 is None:
            box = getattr(results, "box", None)
            if box is not None and hasattr(box, "metrics"):
                m = box.metrics
                if len(m) >= 4:
                    precision = float(m[0])
                    recall = float(m[1])
                    map50 = float(m[2])
                    map50_95 = float(m[3])
    except Exception:
        pass



    if precision is not None and recall is not None:
        denom = precision + recall
        if denom > 0:
            f1 = 2 * precision * recall / denom

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "map50_95": map50_95,
    }


def _fmt(v):
    return "N/A" if v is None else v


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

    model = YOLO(str(MODEL_PATH))

    data_yaml_to_use = DATA_YAML
    try:
        # Validate first attempt
        print(f"[INFO] Validating on: {DATA_YAML}")
        results = model.val(data=str(DATA_YAML), plots=False, verbose=False)
        metrics = _best_effort_metrics_from_val_results(results)
    except FileNotFoundError:
        # Rewrite and retry
        data_yaml_to_use = _rewrite_data_yaml_to_absolute(DATA_YAML)
        print(f"[WARN] Initial validation failed due to dataset paths. Retrying with: {data_yaml_to_use}")
        results = model.val(data=str(data_yaml_to_use), plots=False, verbose=False)
        metrics = _best_effort_metrics_from_val_results(results)

    print("\nValidation Metrics (final model):")
    print("Precision:", _fmt(metrics["precision"]))
    print("Recall:", _fmt(metrics["recall"]))
    print("F1 Score:", _fmt(metrics["f1"]))
    print("mAP50:", _fmt(metrics["map50"]))
    print("mAP50-95:", _fmt(metrics["map50_95"]))


if __name__ == "__main__":
    main()

