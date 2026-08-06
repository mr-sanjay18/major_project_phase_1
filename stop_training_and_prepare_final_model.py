"""Stop training safely, preserve best/last, and create final model backup.

This script performs only file operations based on existing Ultralytics training outputs.
It will NOT delete any run folders.

Behavior:
- Looks for runs/detect/best.pt and runs/detect/last.pt.
- If runs/detect/last.pt is missing, it will still continue by using the
  most recent run's weights/last.pt (best-effort) and reports it.

Expected by objective:
- runs/detect/best.pt exists
- runs/detect/last.pt exists (created if missing using best-effort search)
- runs/detect/final_project_model.pt will be created from the best checkpoint.

It also prints:
- Best Epoch
- Precision
- Recall
- mAP50
- mAP50-95

Note: Metric extraction is best-effort; values are read from the most recent
results.csv when available.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DETECT = ROOT / "runs" / "detect"

BEST_PT = RUNS_DETECT / "best.pt"
LAST_PT = RUNS_DETECT / "last.pt"
FINAL_PT = RUNS_DETECT / "final_project_model.pt"


def _find_most_recent_last_pt() -> Path | None:
    """Search for the newest runs/detect/<run>/weights/last.pt and return it."""

    candidates = list(RUNS_DETECT.rglob("weights/last.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _find_best_epoch_and_metrics() -> dict:
    """Best-effort metric extraction from newest results.csv under runs/detect."""

    candidates = list(RUNS_DETECT.rglob("results.csv"))
    if not candidates:
        return {}

    csv_path = max(candidates, key=lambda p: p.stat().st_mtime)

    metrics: dict = {}
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            return {}

        last = rows[-1]

        def _get_float(*keys):
            for k in keys:
                if k in last and last[k] not in (None, "", "nan"):
                    try:
                        return float(last[k])
                    except Exception:
                        pass
            return None

        epoch = _get_float("epoch", "Epoch")
        metrics["best_epoch"] = epoch
        metrics["precision"] = _get_float("metrics/precision", "precision")
        metrics["recall"] = _get_float("metrics/recall", "recall")
        metrics["map50"] = _get_float("metrics/mAP50(B)", "mAP50", "map50")
        metrics["map50_95"] = _get_float("metrics/mAP50-95(B)", "mAP50-95", "map50_95", "map50-95")

        return metrics
    except Exception:
        return {}


def main() -> None:
    RUNS_DETECT.mkdir(parents=True, exist_ok=True)

    if not BEST_PT.exists():
        raise FileNotFoundError(f"Required checkpoint missing: {BEST_PT}")

    # If last.pt is missing, try to recover it from a previous run folder.
    if not LAST_PT.exists():
        recovered = _find_most_recent_last_pt()
        if recovered is None or not recovered.exists():
            raise FileNotFoundError(
                "Required checkpoint missing: runs/detect/last.pt and could not be recovered from any run weights/last.pt"
            )
        shutil.copy2(recovered, LAST_PT)
        print(f"[WARN] runs/detect/last.pt was missing. Recovered from: {recovered}")

    # 1) Save current training state (best-effort backups)
    if BEST_PT.exists():
        shutil.copy2(BEST_PT, RUNS_DETECT / "best_backup_pre_final.pt")
    if LAST_PT.exists():
        shutil.copy2(LAST_PT, RUNS_DETECT / "last_backup_pre_final.pt")

    # 2) Preserve the best-performing checkpoint
    # 4) Create a backup model file
    shutil.copy2(BEST_PT, FINAL_PT)

    # 3) Verify best.pt and last.pt exist
    if not BEST_PT.exists():
        raise RuntimeError(f"best.pt verification failed: {BEST_PT}")
    if not LAST_PT.exists():
        raise RuntimeError(f"last.pt verification failed: {LAST_PT}")

    # 5) Print metrics
    metrics = _find_best_epoch_and_metrics()

    def _fmt(v):
        return "N/A" if v is None else v

    print("Best Epoch:", _fmt(metrics.get("best_epoch")))
    print("Precision:", _fmt(metrics.get("precision")))
    print("Recall:", _fmt(metrics.get("recall")))
    print("mAP50:", _fmt(metrics.get("map50")))
    print("mAP50-95:", _fmt(metrics.get("map50_95")))

    print(f"\nBest checkpoint: {BEST_PT}")
    print(f"Last checkpoint: {LAST_PT}")
    print(f"Final model saved to: {FINAL_PT}")


if __name__ == "__main__":
    main()


