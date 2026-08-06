from camera_service import CameraService

# NOTE: /video endpoint must remain unchanged (MJPEG streaming).
# We delegate all capture + inference + annotations to the shared CameraService.

SERVICE = CameraService(
    model_path="runs/detect/final_project_model.pt",
    camera_index=0,
    conf=0.45,
)


def generate_frames():
    # Preserve original behavior: /video continuously yields frames.
    # Start camera on demand.
    if not SERVICE.is_running():
        SERVICE.start_camera()

    yield from SERVICE.stream_generator()


# Convenience functions used by Flask routes
start_camera = SERVICE.start_camera
stop_camera = SERVICE.stop_camera
start_recording = SERVICE.start_recording
stop_recording = SERVICE.stop_recording
capture_screenshot = SERVICE.capture_screenshot
status = SERVICE.status
recent_detections = SERVICE.recent_detections
recent_recordings = SERVICE.recent_recordings
recent_screenshots = SERVICE.recent_screenshots
pop_notifications = SERVICE.pop_notifications
reset_statistics = SERVICE.reset_statistics
recording_status = SERVICE.recording_status

# Auto-recording mode (dashboard toggle)
set_auto_recording_enabled = SERVICE.set_auto_recording_enabled
auto_recording_status = SERVICE.auto_recording_status



