# models/

This directory is reserved for trained model weight files.

## Expected Model Filename

The application loads the trained YOLO model from:

```
runs/detect/final_project_model.pt
```

However, this repository intentionally does **not** include large `.pt` weight files
(they exceed the GitHub file size limit and are excluded via `.gitignore`).

## Where to Place the Model

Place the trained model file at the following path before running the application:

```
runs/detect/final_project_model.pt
```

## Filename Reference

| File | Purpose |
|------|---------|
| `final_project_model.pt` | The main trained YOLO detection model used by the Flask app |

## Notes

- The model is loaded in `camera.py` via `CameraService(model_path="runs/detect/final_project_model.pt", ...)`.
- If you only have a backup name such as `best_backup.pt` or `best.pt`, rename it to
  `final_project_model.pt` (or update the path in `camera.py`) so the application can find it.
- Do not store large model weights in this repository; keep them local or in a model
  registry / cloud storage.
