from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import List


def read_csv_columns_and_rows(path: Path):
    with path.open('r', newline='', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    return cols, len(rows)


from datetime import datetime

def file_mtime_str(p: Path) -> str:
    try:
        return datetime.fromtimestamp(p.stat().st_mtime).isoformat(sep=' ', timespec='seconds')
    except Exception:
        return 'NA'


def file_size_str(p: Path) -> str:
    try:
        return str(p.stat().st_size)
    except Exception:
        return 'NA'


def main():
    base = Path('runs/detect')
    out_path = Path('runs_detect_debug.txt')

    if not base.exists():
        raise SystemExit(f"Base not found: {base.resolve()}")

    # Discover
    results_csvs = sorted(list(base.rglob('results.csv')))
    best_pts = sorted(list(base.rglob('best.pt')))
    last_pts = sorted(list(base.rglob('last.pt')))
    args_yamls = sorted(list(base.rglob('args.yaml')))

    lines: List[str] = []

    lines.append('=====================')
    lines.append('RUN DISCOVERY')
    lines.append('=====================')
    lines.append('')

    # Print global lists (every discovered)
    lines.append('RESULTS.csv discovered:')
    for p in results_csvs:
        lines.append(str(p))
    lines.append('')

    lines.append('BEST.pt discovered:')
    for p in best_pts:
        try:
            st = p.stat()
            lines.append(f"{p.resolve()}  (size={st.st_size} bytes, mtime={file_mtime_str(p)})")
        except Exception:
            lines.append(str(p))
    lines.append('')

    lines.append('LAST.pt discovered:')
    for p in last_pts:
        try:
            st = p.stat()
            lines.append(f"{p.resolve()}  (size={st.st_size} bytes, mtime={file_mtime_str(p)})")
        except Exception:
            lines.append(str(p))
    lines.append('')

    lines.append('args.yaml discovered:')
    for p in args_yamls:
        lines.append(str(p))
    lines.append('')

    # For quick lookup of weights nearest to each results.csv
    for res_csv in results_csvs:
        lines.append('=====================')
        lines.append('CSV:')
        lines.append(str(res_csv))
        lines.append('')

        cols, nrows = read_csv_columns_and_rows(res_csv)
        lines.append('Columns:')
        lines.append(', '.join(cols))
        lines.append('')
        lines.append('Rows:')
        lines.append(str(nrows))
        lines.append('')

        # Find any best.pt/last.pt under the same run directory (res_csv.parent) or descendants
        # (Because earlier logic assumed fixed layout.)
        candidates_best = list(res_csv.parent.rglob('best.pt'))
        candidates_last = list(res_csv.parent.rglob('last.pt'))

        # Print best.pt first (format requirement says: "Weights: <best.pt path>")
        if candidates_best:
            # choose the most recently modified
            candidates_best_sorted = sorted(candidates_best, key=lambda p: p.stat().st_mtime, reverse=True)
            b = candidates_best_sorted[0]
            lines.append('Weights:')
            lines.append(str(b.resolve()))
        else:
            lines.append('Weights:')
            lines.append('None found under results.csv parent tree')

        if candidates_last:
            l = sorted(candidates_last, key=lambda p: p.stat().st_mtime, reverse=True)[0]
            lines.append('Last.pt:')
            lines.append(f"{l}  (size={file_size_str(l)} bytes, mtime={file_mtime_str(l)})")

        lines.append('')

    out_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"Wrote debug output to: {out_path.resolve()}")


if __name__ == '__main__':
    main()

