from ultralytics import YOLO


def main():
    model = YOLO("runs/detect/final_project_model.pt")

    # Support CLI usage: python test_image.py --image path/to.jpg
    # Keep backward compatibility: if --image is not provided, prompt.
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--image",
        default=None,
        help="Path to input image (e.g. Suspicious_Data/suspicious_1779174140.jpg)",
    )
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = ap.parse_args()

    image_path = args.image
    if not image_path:
        image_path = input("Enter image path: ").strip()

    results = model.predict(
        source=image_path,
        conf=args.conf,
        save=True,
        show=True,
        verbose=False,
    )

    print("Detection completed!")

    # Print a short summary to the terminal
    r0 = results[0] if results else None
    boxes = getattr(r0, "boxes", None)
    if boxes is None or len(boxes) == 0:
        print("No detections.")
    else:
        cls_ids = boxes.cls.tolist()
        confs = boxes.conf.tolist()
        names = getattr(r0, "names", None) or model.names
        for i, cls_id in enumerate(cls_ids):
            name = names.get(int(cls_id), str(int(cls_id))) if isinstance(names, dict) else str(int(cls_id))
            print(f"- {name} conf={confs[i]:.3f}")


if __name__ == "__main__":
    main()

