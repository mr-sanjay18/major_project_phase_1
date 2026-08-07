# models/

This directory is reserved for trained model weight files.

## Production Model (Included in Repository)

The **production model** `runs/detect/final_project_model.pt` is **included in this
repository** so the application runs out-of-the-box after cloning.

```
runs/detect/final_project_model.pt
```

This is the model loaded by the application in `camera.py`:

```python
CameraService(model_path="runs/detect/final_project_model.pt", ...)
```

## Filename Reference

| File | Purpose |
|------|---------|
| `final_project_model.pt` | The main production YOLO detection model used by the Flask app (included in the repo) |

## Notes

- The production model is tracked by Git so a fresh clone can run without manual download.
- **Do not commit** other training checkpoints, experimental weights, or backups
  (e.g. `best.pt`, `last.pt`, `best_backup.pt`, `*_backup.pt`). These are ignored by
  `.gitignore` and should remain local or in a model registry / cloud storage.
- Future experimental or training weight files should **not** be committed to the repository.
