from __future__ import annotations

import csv
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


def _safe_read_csv(path: Path):
    """Read results.csv robustly without relying on pandas (to minimize environment issues)."""
    # Use csv module; results.csv from Ultralytics is usually: Epoch,Precision,Recall,F1,mAP50,mAP50-95,...
    with path.open('r', newline='', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows


def _to_float(x: str) -> Optional[float]:
    if x is None:
        return None
    x = str(x).strip()
    if not x:
        return None
    try:
        return float(x)
    except Exception:
        return None


def _to_int(x: str) -> Optional[int]:
    v = _to_float(x)
    if v is None:
        return None
    return int(v)


@dataclass
class RunMetrics:
    run_name: str
    best_epoch: int
    best_precision: float
    best_recall: float
    best_map50: float
    best_map50_95: float
    checkpoint_path: Path


def find_runs(base: Path) -> List[Tuple[Path, Path]]:
    """Return list of (results_csv, best_pt_candidate).

    This is intentionally tolerant:
    - results.csv may not sit next to weights/best.pt.
    - we search within the same run directory tree for plausible best checkpoints.
    """
    pairs: List[Tuple[Path, Path]] = []
    for results_csv in base.rglob('results.csv'):
        run_dir = results_csv.parent

        # First try the common layout
        direct = run_dir / 'weights' / 'best.pt'
        candidates: List[Path] = []
        if direct.exists():
            candidates = [direct]
        else:
            # Search within this run directory for best.pt
            # e.g. runs/detect/<run>/weights/best.pt or runs/detect/<run>/weights/<...>/best.pt
            candidates = list(run_dir.rglob('best.pt'))
            # Filter only those that look like weights checkpoints
            candidates = [c for c in candidates if 'weights' in c.parts]

        if candidates:
            # Pick the most recently modified checkpoint as representative
            candidates_sorted = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
            pairs.append((results_csv, candidates_sorted[0]))

    return pairs



def pick_best_from_results(results_csv: Path, best_pt: Path, base: Path) -> Optional[RunMetrics]:
    rows = _safe_read_csv(results_csv)
    if not rows:
        return None

    # Normalize header keys
    header_keys = list(rows[0].keys())
    lower_to_original = {str(k).strip().lower(): k for k in header_keys}

    def col(*candidates: str) -> Optional[str]:
        for cand in candidates:
            k = lower_to_original.get(cand.lower())
            if k is not None:
                return k
        return None

    c_epoch = col('epoch')
    c_precision = col('precision')
    c_recall = col('recall')
    c_map50 = col('map50', 'map50 ')  # be tolerant
    c_map50_95 = col('map50-95', 'map50_95', 'map50 95', 'map50- 95')

    missing = [name for name, c in [('epoch', c_epoch), ('precision', c_precision), ('recall', c_recall), ('map50', c_map50), ('map50-95', c_map50_95)] if c is None]
    if missing:
        # Can't compute metrics
        return None

    best_row = None
    best_map50 = None

    for r in rows:
        m50 = _to_float(r.get(c_map50))
        if m50 is None:
            continue
        if best_map50 is None or m50 > best_map50:
            best_map50 = m50
            best_row = r

    if best_row is None or best_map50 is None:
        return None

    epoch = _to_int(best_row.get(c_epoch))
    prec = _to_float(best_row.get(c_precision))
    rec = _to_float(best_row.get(c_recall))
    m5095 = _to_float(best_row.get(c_map50_95))

    if epoch is None or prec is None or rec is None or m5095 is None:
        return None

    run_name = str(results_csv.parent.relative_to(base))
    return RunMetrics(
        run_name=run_name,
        best_epoch=epoch,
        best_precision=prec,
        best_recall=rec,
        best_map50=best_map50,
        best_map50_95=m5095,
        checkpoint_path=best_pt,
    )


def write_audit_csv(out_path: Path, items: List[RunMetrics]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Rank', 'Run Name', 'Best Epoch', 'Precision', 'Recall', 'mAP50', 'mAP50-95', 'Checkpoint'])
        for idx, it in enumerate(items, start=1):
            w.writerow([idx, it.run_name, it.best_epoch, it.best_precision, it.best_recall, it.best_map50, it.best_map50_95, str(it.checkpoint_path)])


def main():
    base = Path('runs/detect')
    if not base.exists():
        raise SystemExit(f"Base path not found: {base.resolve()}")

    pairs = find_runs(base)
    metrics: List[RunMetrics] = []

    for results_csv, best_pt in pairs:
        rm = pick_best_from_results(results_csv, best_pt, base)
        if rm is not None:
            metrics.append(rm)

    if not metrics:
        print('No eligible runs found (need results.csv + weights/best.pt with required columns).')
        return

    # Sort by mAP50 then mAP50-95
    metrics_sorted = sorted(metrics, key=lambda x: (x.best_map50, x.best_map50_95), reverse=True)

    print('TOP 5 RUNS (ranked by mAP50, then mAP50-95):')
    for it in metrics_sorted[:5]:
        print(f"- {it.run_name} | epoch={it.best_epoch} | P={it.best_precision:.6f} | R={it.best_recall:.6f} | mAP50={it.best_map50:.6f} | mAP50-95={it.best_map50_95:.6f} | ckpt={it.checkpoint_path}")

    best = metrics_sorted[0]

    verified = base / 'final_project_model_verified.pt'
    if verified.exists():
        print(f"Verified checkpoint already exists; not overwriting: {verified}")
    else:
        shutil.copy2(best.checkpoint_path, verified)
        print(f"Copied best checkpoint to: {verified}")

    audit_csv = base / 'best_model_audit.csv'
    write_audit_csv(audit_csv, metrics_sorted)
    print(f"Saved audit report: {audit_csv}")

    print('\n=========================')
    print('TRUE BEST MODEL')
    print('=========================')
    print(f"Run: {best.run_name}")
    print(f"Epoch: {best.best_epoch}")
    print(f"Precision: {best.best_precision:.6f}")
    print(f"Recall: {best.best_recall:.6f}")
    print(f"mAP50: {best.best_map50:.6f}")
    print(f"mAP50-95: {best.best_map50_95:.6f}")
    print(f"Checkpoint: {best.checkpoint_path}")


if __name__ == '__main__':
    main()

