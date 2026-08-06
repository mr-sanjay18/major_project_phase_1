import os
import glob
import hashlib
import shutil
from pathlib import Path

# ------------------------------------------------------------
# Merge YOLO datasets (old dataset + new dataset)
# - Keep class IDs fixed for: knife(0), pistol(1), smartphone(2)
# - Remap new dataset classes:
#     new: knife=2 -> out: 0
#     new: pistol=0 -> out: 1
#     new: smartphone=1 -> out: 2
# - Drop new classes:
#     monedero=3, billete=4, tarjeta=5
# - Validate after remap
# - Remove invalid labels + corrupted images (best-effort)
# - Remove duplicates by image hash (best-effort)
# ------------------------------------------------------------

# Existing dataset (current project)
OLD_DATA_ROOT = Path(r"..\dataset_weapon_yolo")

# New dataset
NEW_DATA_ROOT = Path(r"C:\Users\Admin\Downloads\archive (10)\weapon-detection")

# Output merged dataset location (DO NOT change any existing project structure)
OUT_ROOT = Path(r"merged_weapon_dataset_v2")
OUT_TRAIN_IMG = OUT_ROOT / "train" / "images"
OUT_TRAIN_LAB = OUT_ROOT / "train" / "labels"
OUT_VAL_IMG = OUT_ROOT / "valid" / "images"
OUT_VAL_LAB = OUT_ROOT / "valid" / "labels"

# Output data.yaml
OUT_DATA_YAML = OUT_ROOT / "data.yaml"

# New dataset YAML names order from analysis:
# names: ['pistol', 'smartphone', 'knife', 'monedero', 'billete', 'tarjeta']
# IDs: pistol=0, smartphone=1, knife=2, monedero=3, billete=4, tarjeta=5
# Target IDs in old model:
# 0=knife, 1=pistol, 2=smartphone

REMAPPED_KEEP = {
    # new_id -> out_id
    2: 0,  # knife
    0: 1,  # pistol
    1: 2,  # smartphone
}
DROP_NEW_IDS = {3, 4, 5}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def is_image_corrupt(path: Path) -> bool:
    # Best-effort corruption check without heavy dependencies.
    # Use PIL if available.
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        return False
    except Exception:
        return True


def yolo_validate_and_remap_label(label_text: str):
    """Returns (out_lines, kept_class_ids_set).
    out_lines is normalized YOLO label lines for out_id in {0,1,2}.
    Invalid lines are dropped.
    """
    out_lines = []
    kept = set()

    for raw_ln in label_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 5:
            continue

        try:
            new_cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except Exception:
            continue

        if new_cls in DROP_NEW_IDS:
            continue
        if new_cls not in REMAPPED_KEEP:
            continue

        # coords should be normalized (0..1). If they are not, drop line.
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
            continue

        out_cls = REMAPPED_KEEP[new_cls]
        kept.add(out_cls)
        out_lines.append(f"{out_cls} {x} {y} {w} {h}")

    return out_lines, kept


def gather_split_old(split_name: str):
    # Old dataset uses: train/images + train/labels, valid/images + valid/labels
    if split_name == "train":
        img_dir = OLD_DATA_ROOT / "train" / "images"
        lab_dir = OLD_DATA_ROOT / "train" / "labels"
    else:
        img_dir = OLD_DATA_ROOT / "valid" / "images"
        lab_dir = OLD_DATA_ROOT / "valid" / "labels"

    imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    return imgs, lab_dir


def gather_split_new(split_name: str):
    # New dataset uses: train/images + train/labels, val/images + val/labels
    if split_name == "train":
        img_dir = NEW_DATA_ROOT / "train" / "images"
        lab_dir = NEW_DATA_ROOT / "train" / "labels"
    else:
        img_dir = NEW_DATA_ROOT / "val" / "images"
        lab_dir = NEW_DATA_ROOT / "val" / "labels"

    imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    return imgs, lab_dir


def ensure_dirs():
    for d in [OUT_TRAIN_IMG, OUT_TRAIN_LAB, OUT_VAL_IMG, OUT_VAL_LAB]:
        d.mkdir(parents=True, exist_ok=True)


def write_label(out_lab_path: Path, lines):
    out_lab_path.parent.mkdir(parents=True, exist_ok=True)
    with out_lab_path.open("w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln.rstrip() + "\n")


def main():
    ensure_dirs()

    # Reset output (avoid stale files)
    for d in [OUT_TRAIN_IMG, OUT_TRAIN_LAB, OUT_VAL_IMG, OUT_VAL_LAB]:
        if d.exists():
            for p in d.glob("*"):
                if p.is_file():
                    p.unlink()

    # Duplicate removal by hash across merged set per split
    seen_hashes_train = set()
    seen_hashes_val = set()

    stats = {
        "train": {"images_kept": 0, "labels_kept": 0, "dropped_due_to_no_valid_labels": 0},
        "valid": {"images_kept": 0, "labels_kept": 0, "dropped_due_to_no_valid_labels": 0},
        "old": {"dropped_images_corrupt": 0},
        "new": {"dropped_images_corrupt": 0, "dropped_labels_empty": 0},
    }

    def process_image_set(split_name: str, imgs: list[Path], lab_dir: Path, is_old: bool):
        out_img_dir = OUT_TRAIN_IMG if split_name == "train" else OUT_VAL_IMG
        out_lab_dir = OUT_TRAIN_LAB if split_name == "train" else OUT_VAL_LAB
        seen_hashes = seen_hashes_train if split_name == "train" else seen_hashes_val

        for img_path in imgs:
            img_hash = None
            try:
                if is_image_corrupt(img_path):
                    stats["old" if is_old else "new"]["dropped_images_corrupt"] += 1
                    continue
            except Exception:
                # if corruption check fails, keep conservative and drop
                stats["old" if is_old else "new"]["dropped_images_corrupt"] += 1
                continue

            # duplicate check
            try:
                img_hash = md5_file(img_path)
            except Exception:
                continue
            if img_hash in seen_hashes:
                continue

            # label path convention: same basename .txt
            base = img_path.stem
            in_lab_path = (lab_dir / f"{base}.txt")
            out_img_path = out_img_dir / img_path.name
            out_lab_path = out_lab_dir / f"{base}.txt"

            if not in_lab_path.exists():
                # Old/new dataset should align, but if missing labels, skip image
                continue

            if is_old:
                # old labels already target IDs 0/1/2. Validate basic format.
                try:
                    label_text = in_lab_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue

                out_lines = []
                kept = set()
                for raw_ln in label_text.splitlines():
                    ln = raw_ln.strip()
                    if not ln:
                        continue
                    parts = ln.split()
                    if len(parts) != 5:
                        continue
                    try:
                        cls = int(float(parts[0]))
                        x, y, w, h = map(float, parts[1:])
                    except Exception:
                        continue

                    if cls not in (0, 1, 2):
                        continue
                    if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                        continue

                    out_lines.append(f"{cls} {x} {y} {w} {h}")
                    kept.add(cls)

                if not out_lines:
                    stats[split_name]["dropped_due_to_no_valid_labels"] += 1
                    continue

                # write outputs
                shutil.copy2(img_path, out_img_path)
                write_label(out_lab_path, out_lines)

                seen_hashes.add(img_hash)
                stats[split_name]["images_kept"] += 1
                stats[split_name]["labels_kept"] += 1

            else:
                # new: remap+drop classes
                try:
                    label_text = in_lab_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue

                out_lines, kept = yolo_validate_and_remap_label(label_text)
                if not out_lines:
                    stats[split_name]["dropped_due_to_no_valid_labels"] += 1
                    continue

                shutil.copy2(img_path, out_img_path)
                write_label(out_lab_path, out_lines)

                seen_hashes.add(img_hash)
                stats[split_name]["images_kept"] += 1
                stats[split_name]["labels_kept"] += 1

    # Process OLD first
    for split in ["train", "valid"]:
        imgs, lab_dir = gather_split_old(split)
        # old split mapping: old valid->OUT valid
        process_image_set(split, imgs, lab_dir, is_old=True)

    # Process NEW
    for split in ["train", "valid"]:
        if split == "train":
            imgs, lab_dir = gather_split_new("train")
            process_image_set(split, imgs, lab_dir, is_old=False)
        else:
            imgs, lab_dir = gather_split_new("val")
            process_image_set(split, imgs, lab_dir, is_old=False)

    # Write output data.yaml
    # Use OUT_ROOT with relative paths as ultralytics expects.
    names = {0: "knife", 1: "pistol", 2: "smartphone"}
    out_yaml = (
        f"train: {OUT_ROOT.as_posix()}/train/images\n"
        f"val: {OUT_ROOT.as_posix()}/valid/images\n"
        f"test: {OUT_ROOT.as_posix()}/valid/images\n"
        f"names:\n"
        f"  0: knife\n"
        f"  1: pistol\n"
        f"  2: smartphone\n"
    )
    OUT_DATA_YAML.write_text(out_yaml, encoding="utf-8")

    # Final statistics
    def count_dir(split_name: str):
        out_img_dir = OUT_TRAIN_IMG if split_name == "train" else OUT_VAL_IMG
        out_lab_dir = OUT_TRAIN_LAB if split_name == "train" else OUT_VAL_LAB
        imgs = [p for p in out_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        labs = [p for p in out_lab_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
        return len(imgs), len(labs)

    t_img, t_lab = count_dir("train")
    v_img, v_lab = count_dir("valid")

    # Print merged stats
    print("\n========== MERGED DATASET SUMMARY ==========")
    print("Output root:", OUT_ROOT)
    print("Train images/labels:", t_img, "/", t_lab)
    print("Valid images/labels:", v_img, "/", v_lab)
    print("Stats dict:", stats)
    print("data.yaml:", OUT_DATA_YAML)

    # Basic label integrity check
    def integrity_check(split_name: str):
        out_lab_dir = OUT_TRAIN_LAB if split_name == "train" else OUT_VAL_LAB
        bad = 0
        total = 0
        for lp in out_lab_dir.iterdir():
            if not lp.is_file() or lp.suffix.lower() != ".txt":
                continue
            total += 1
            txt = lp.read_text(encoding="utf-8", errors="ignore")
            ok_any = False
            for ln in txt.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:])
                    if cls in (0, 1, 2) and all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                        ok_any = True
                except Exception:
                    continue
            if not ok_any:
                bad += 1
        return total, bad

    t_total, t_bad = integrity_check("train")
    v_total, v_bad = integrity_check("valid")
    print("Label integrity check:")
    print("  Train label files:", t_total, "bad:", t_bad)
    print("  Valid label files:", v_total, "bad:", v_bad)
    print("================================================\n")


if __name__ == "__main__":
    main()

