# YOLOv8 Weapon Detection - Final Model Testing

## Final model
- Expected model file: `runs/detect/final_project_model.pt`

## Scripts
1. `stop_training_and_prepare_final_model.py`
   - Verifies `runs/detect/best.pt` and `runs/detect/last.pt`
   - Copies `best.pt` -> `runs/detect/final_project_model.pt`
   - Does **not** delete any run folders

2. `test_image.py`
   - Usage: `python test_image.py --image path/to/image.jpg`

3. `test_video.py`
   - Usage: `python test_video.py --video path/to/video.mp4`

4. `test_webcam.py`
   - Usage: `python test_webcam.py`

5. `validate_final_model_quick.py`
   - Runs a quick validation and prints Precision/Recall/F1/mAP50/mAP50-95

