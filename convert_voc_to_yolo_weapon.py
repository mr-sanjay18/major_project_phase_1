import os
import glob
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict

from PIL import Image


SRC_ROOT = r"c:/Users/Admin/Downloads/archive (8)/Sohas_weapon-Detection"
OUT_ROOT = r"c:/Users/Admin/Downloads/dataset_weapon_yolo"

CLASSES = ["knife", "pistol", "smartphone"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Split: 70/20/10
SPLIT_RATIOS = {"train": 0.7, "valid": 0.2, "test": 0.1}

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def ensure_dirs(root: str):
    for split in ("train", "valid", "test"):
        os.makedirs(os.path.join(root, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(root, split, "labels"), exist_ok=True)


def list_images(src_root: str):
    images_train = glob.glob(os.path.join(src_root, "images", "*"))
    images_val = glob.glob(os.path.join(src_root, "images_test", "*"))
    images = []
    for p in images_train + images_val:
        ext = os.path.splitext(p)[1].lower()
        if ext in IMG_EXTS:
            images.append(p)
    img_by_name = {os.path.basename(p): p for p in images}
    return images, img_by_name


def parse_xml_files(src_root: str):
    xmls_train = glob.glob(os.path.join(src_root, "annotations", "xmls", "*.xml"))
    xmls_val = glob.glob(os.path.join(src_root, "annotations_test", "xmls", "*.xml"))
    return xmls_train + xmls_val


def voc_box_to_yolo(xmin, ymin, xmax, ymax, w, h):
    x_center = ((xmin + xmax) / 2.0) / w
    y_center = ((ymin + ymax) / 2.0) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return x_center, y_center, bw, bh


def main():
    ensure_dirs(OUT_ROOT)

    img_files, img_path_by_name = list_images(SRC_ROOT)
    img_names = set(img_path_by_name.keys())

    xml_files = parse_xml_files(SRC_ROOT)

    # Build image -> list(xml_paths) mapping for images that exist and have at least one desired class.
    image_to_xmls = defaultdict(list)
    pairs_used = 0

    # Also collect which images contain desired classes (object-level)
    images_with_desired_classes = set()

    for xp in xml_files:
        try:
            root = ET.parse(xp).getroot()
        except Exception:
            continue

        fn = root.findtext("filename")
        if not fn or fn not in img_names:
            continue

        desired_found = False
        for obj in root.findall("object"):
            name = obj.findtext("name")
            if name in CLS_TO_ID:
                desired_found = True
                break

        if desired_found:
            image_to_xmls[fn].append(xp)
            images_with_desired_classes.add(fn)
            pairs_used += 1

    all_images = sorted(images_with_desired_classes)
    if not all_images:
        raise SystemExit("No usable images found for the requested classes.")

    random.seed(42)
    random.shuffle(all_images)

    N = len(all_images)
    train_n = int(SPLIT_RATIOS["train"] * N)
    valid_n = int(SPLIT_RATIOS["valid"] * N)
    # test gets the remainder
    test_n = N - (train_n + valid_n)

    train_imgs = all_images[:train_n]
    valid_imgs = all_images[train_n : train_n + valid_n]
    test_imgs = all_images[train_n + valid_n : train_n + valid_n + test_n]

    split_map = {fn: "train" for fn in train_imgs}
    split_map.update({fn: "valid" for fn in valid_imgs})
    split_map.update({fn: "test" for fn in test_imgs})

    label_counts = {"train": 0, "valid": 0, "test": 0}
    img_counts = {"train": 0, "valid": 0, "test": 0}

    for fn, split in split_map.items():
        # Determine image size
        ip = img_path_by_name[fn]
        with Image.open(ip) as im:
            w, h = im.size

        lines = []

        for xp in image_to_xmls[fn]:
            root = ET.parse(xp).getroot()
            for obj in root.findall("object"):
                name = obj.findtext("name")
                if name not in CLS_TO_ID:
                    continue

                bb = obj.find("bndbox")
                if bb is None:
                    continue

                def ftext(tag):
                    t = bb.findtext(tag)
                    return float(t) if t is not None else None

                xmin = ftext("xmin")
                ymin = ftext("ymin")
                xmax = ftext("xmax")
                ymax = ftext("ymax")
                if None in (xmin, ymin, xmax, ymax):
                    continue

                # Clamp
                xmin = max(0.0, min(xmin, w - 1))
                xmax = max(0.0, min(xmax, w - 1))
                ymin = max(0.0, min(ymin, h - 1))
                ymax = max(0.0, min(ymax, h - 1))

                if xmax <= xmin or ymax <= ymin:
                    continue

                x_c, y_c, bw, bh = voc_box_to_yolo(xmin, ymin, xmax, ymax, w, h)

                # Clamp normalized just in case
                x_c = max(0.0, min(1.0, x_c))
                y_c = max(0.0, min(1.0, y_c))
                bw = max(0.0, min(1.0, bw))
                bh = max(0.0, min(1.0, bh))

                lines.append(f"{CLS_TO_ID[name]} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}")

        # Copy image
        dst_img = os.path.join(OUT_ROOT, split, "images", fn)
        if not os.path.exists(dst_img):
            shutil.copy2(ip, dst_img)

        # Write labels
        dst_lab = os.path.join(OUT_ROOT, split, "labels", os.path.splitext(fn)[0] + ".txt")
        with open(dst_lab, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        label_counts[split] += len(lines)
        img_counts[split] += 1

    # data.yaml
    data_yaml_path = os.path.join(OUT_ROOT, "data.yaml")
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {OUT_ROOT.replace('\\\\', '/')}\n")
        f.write("train: train/images\n")
        f.write("val: valid/images\n")
        f.write("test: test/images\n")
        f.write("names:\n")
        for i, name in enumerate(CLASSES):
            f.write(f"  {i}: {name}\n")

    print("OUT_ROOT:", OUT_ROOT)
    print("Total usable images:", N)
    print("Images per split:", img_counts)
    print("Labels per split (total bbox lines):", label_counts)
    print("XMLs that contributed to usable images:", len(xml_files))
    print("Created:", data_yaml_path)


if __name__ == "__main__":
    main()

