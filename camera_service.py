import os
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectionSummary:
    current_object: str = "SAFE"
    confidence: float = 0.0
    threat_level: str = "LOW"
    inference_time_ms: float = 0.0
    fps: float = 0.0
    detection_count: int = 0
    last_detection_time: float = 0.0


class CameraService:
    """Background service that owns:
    - webcam capture
    - YOLO inference
    - MJPEG frame rendering (for /video)
    - recording (manual + automatic)
    - screenshots
    """

    def __init__(
        self,
        model_path: str,
        camera_index: int = 0,
        conf: float = 0.45,
        output_dir_recordings: str = "recordings",
        output_dir_screenshots: str = "screenshots",
    ):
        self.model_path = model_path
        self.camera_index = camera_index
        self.conf = conf

        self.output_dir_recordings = Path(output_dir_recordings)
        self.output_dir_recordings.mkdir(parents=True, exist_ok=True)
        self.output_dir_screenshots = Path(output_dir_screenshots)
        self.output_dir_screenshots.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

        self._camera: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._stop_event = threading.Event()

        self._latest_jpeg: Optional[bytes] = None
        self._latest_annotated_bgr: Optional[np.ndarray] = None
        self._latest_detection: DetectionSummary = DetectionSummary()

        self._frame_times: List[float] = []
        self._last_inference_time_ms: float = 0.0

        # Recording state
        self._recording = False
        self._recording_writer: Optional[cv2.VideoWriter] = None
        self._recording_path: Optional[str] = None
        self._recording_start_ts: float = 0.0
        self._recording_fps: float = 20.0
        self._recording_frame_size: Optional[Tuple[int, int]] = None

        # Automatic recording mode (dashboard toggle)
        self._auto_recording_enabled: bool = False
        self._auto_recording_clip_seconds: float = 15.0  # 10–20 sec requirement
        self._auto_recording_end_ts: float = 0.0



        self._recording_count_today: int = 0
        self._recording_count_total: int = 0
        self._last_recording_path: Optional[str] = None

        # Screenshot state
        self._screenshot_count_today: int = 0
        self._screenshot_count_total: int = 0
        self._last_screenshot_path: Optional[str] = None

        # Auto screenshot cooldown (seconds)
        self._SCREENSHOT_COOLDOWN_SECONDS: float = 5.0
        self._last_auto_screenshot_ts: float = 0.0


        # Recent detections list
        self._recent_detections: List[Dict[str, Any]] = []  # newest first
        self._recent_recordings: List[Dict[str, Any]] = []  # newest first
        self._recent_screenshots: List[Dict[str, Any]] = []  # newest first

        # Notification queue (newest first)
        self._notifications: List[Dict[str, Any]] = []

        # YOLO model
        self._model = YOLO(self.model_path)
        # IMPORTANT: pistol removed. We only treat Knife + Smartphone as suspicious.
        # Any other class id (including pistol id from the model) is treated as SAFE/UNKNOWN.
        self._class_map = {
            0: "Knife",
            2: "Smartphone",
        }


    # ---------------------- Lifecycle ----------------------
    def start_camera(self) -> Tuple[bool, str]:
        with self._lock:
            if self._running:
                return True, "Camera already running"

            self._camera = cv2.VideoCapture(self.camera_index)
            if not self._camera.isOpened():
                self._camera.release()
                self._camera = None
                return False, "Unable to open webcam"

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._running = True
            self._thread.start()
            self._push_notification("Camera Started", "Camera Started")
            return True, "Camera started"

    def stop_camera(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._running:
                return True, "Camera not running"
            self._stop_event.set()

        # wait outside lock
        if self._thread:
            self._thread.join(timeout=5)

        with self._lock:
            self._running = False
            if self._camera is not None:
                try:
                    self._camera.release()
                except Exception:
                    pass
                self._camera = None

            self._stop_recording_locked(graceful=True)
            self._push_notification("Camera Stopped", "Camera Stopped")

        return True, "Camera stopped"

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    # ---------------------- MJPEG frames ----------------------
    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def stream_generator(self):
        # This keeps /video running; it does not own capture.
        last_sent = None
        while True:
            if self.is_running():
                frame = self.get_latest_jpeg()
                if frame is not None and frame != last_sent:
                    last_sent = frame
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    )
                else:
                    time.sleep(0.02)
            else:
                time.sleep(0.1)

    # ---------------------- Recording ----------------------
    def start_recording(self) -> Tuple[bool, str]:
        with self._lock:
            if self._recording:
                return True, "Recording already active"
            if self._latest_annotated_bgr is None:
                return False, "Camera not ready"
            return self._start_recording_locked(manual=True)

    def stop_recording(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._recording:
                return True, "Recording not active"
            self._stop_recording_locked(graceful=True)
            return True, "Recording stopped"

    def set_auto_recording_enabled(self, enabled: bool) -> Tuple[bool, str]:
        with self._lock:
            self._auto_recording_enabled = bool(enabled)
            if not self._auto_recording_enabled and self._auto_recording_end_ts > 0:
                # Stop any currently scheduled auto clip.
                self._auto_recording_end_ts = 0.0
            return True, "Auto recording updated"

    def auto_recording_status(self) -> Dict[str, Any]:
        with self._lock:
            remaining = 0.0
            if self._auto_recording_end_ts > 0:
                remaining = max(0.0, self._auto_recording_end_ts - time.time())
            return {
                "auto_recording_enabled": self._auto_recording_enabled,
                "remaining_seconds": remaining,
            }

    def recording_status(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self._recording and self._recording_start_ts:
                elapsed = time.time() - self._recording_start_ts

            return {
                "recording": self._recording,
                "status_label": "RECORDING" if self._recording else "OFF",
                "elapsed_seconds": elapsed,
                "current_file": self._recording_path,
                "last_recording": self._last_recording_path,
                "recording_count_today": self._recording_count_today,
                "screenshot_count_today": self._screenshot_count_today,
                **self.auto_recording_status(),
            }


    def _start_recording_locked(self, manual: bool) -> Tuple[bool, str]:
        annotated = self._latest_annotated_bgr

        if annotated is None:
            return False, "No frame available"

        now = time.localtime()
        stamp = time.strftime("%Y%m%d_%H%M%S", now)
        filename = f"clip_{stamp}.mp4"
        path = str(self.output_dir_recordings / filename)

        h, w = annotated.shape[:2]
        self._recording_frame_size = (w, h)

        # Use a conservative codec
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, float(self._recording_fps), (w, h))
        if not writer.isOpened():
            return False, "Unable to open video writer"

        self._recording_writer = writer
        self._recording_path = path
        self._recording_start_ts = time.time()
        self._recording = True

        # update counts immediately for dashboard panel
        self._recording_count_total += 1
        self._recording_count_today += 1

        item = {"path": path, "filename": filename, "timestamp": stamp}
        self._recent_recordings.insert(0, item)

        self._push_notification("Recording Started", "Recording Started")
        return True, "Recording started"

    def _stop_recording_locked(self, graceful: bool = True):
        if self._recording_writer is not None:
            try:
                self._recording_writer.release()
            except Exception:
                pass

        self._recording_writer = None
        self._recording = False

        if self._recording_path:
            self._last_recording_path = self._recording_path

            # Ensure latest item has correct path
            self._push_notification("Recording Saved", "Recording Saved")

        self._recording_path = None
        self._recording_start_ts = 0.0

    # ---------------------- Screenshot ----------------------
    def capture_screenshot(self) -> Tuple[bool, str, Optional[str]]:
        with self._lock:
            if self._latest_annotated_bgr is None:
                return False, "Camera not ready", None

            now = time.localtime()
            stamp = time.strftime("%Y%m%d_%H%M%S", now)
            filename = f"screenshot_{stamp}.jpg"
            path = str(self.output_dir_screenshots / filename)

            ok = cv2.imwrite(path, self._latest_annotated_bgr)
            if not ok:
                return False, "Failed to write screenshot", None

            self._screenshot_count_total += 1
            self._screenshot_count_today += 1
            self._last_screenshot_path = path

            item = {"path": path, "filename": filename, "timestamp": stamp}
            self._recent_screenshots.insert(0, item)

            self._push_notification("Screenshot Saved", "Screenshot Saved")

            return True, "Screenshot saved", path

    # ---------------------- Status / APIs ----------------------
    def status(self) -> Dict[str, Any]:
        with self._lock:
            det = self._latest_detection
            return {
                "camera_online": self._running,
                "recording": self._recording,
                "current_object": det.current_object,
                "confidence": det.confidence,
                "threat_level": det.threat_level,
                "fps": det.fps,
                "inference_time_ms": det.inference_time_ms,
                "detection_count": det.detection_count,
                "recording_count_today": self._recording_count_today,
                "screenshot_count_today": self._screenshot_count_today,
                "last_recording": self._last_recording_path,
                "last_screenshot": self._last_screenshot_path,
                "current_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            }

    def recent_detections(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._lock:
            return self._recent_detections[:limit]

    def recent_recordings(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return self._recent_recordings[:limit]

    def recent_screenshots(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return self._recent_screenshots[:limit]

    def pop_notifications(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._notifications[:limit]
            self._notifications = self._notifications[limit:]
            return items

    def reset_statistics(self) -> Dict[str, Any]:
        with self._lock:
            self._recording_count_today = 0
            self._screenshot_count_today = 0
            # leave detection_count intact or reset? dashboard requires only UI counters; do UI totals.
            self._latest_detection.detection_count = 0
            self._recent_detections.clear()
            self._recent_recordings.clear()
            self._recent_screenshots.clear()
            self._auto_screenshot_taken_for_session = False
        return {"ok": True}

    # ---------------------- Loop ----------------------
    def _push_notification(self, title: str, message: str, kind: str = "info"):
        with self._lock:
            self._notifications.insert(0, {"title": title, "message": message, "time": time.time(), "kind": kind})
            # cap
            self._notifications = self._notifications[:30]

    def _class_name(self, cls_id: int) -> str:
        # Only Knife + Smartphone are valid suspicious classes. Others become SAFE.
        mapped = self._class_map.get(int(cls_id))
        return mapped if mapped is not None else "SAFE"

    def _should_capture_auto_screenshot_locked(self, now_ts: float) -> bool:
        """Auto screenshot cooldown gate.
        Must be called while holding _lock (or in code path that assumes lock ownership).
        """
        if not (self._latest_detection.current_object in ("Knife", "Smartphone")):
            return False
        if (now_ts - self._last_auto_screenshot_ts) < self._SCREENSHOT_COOLDOWN_SECONDS:
            return False
        self._last_auto_screenshot_ts = now_ts
        return True

    def _threat_for(self, obj: str) -> Tuple[str, str]:

        # returns (threat_level, status_color_class)
        if obj == "Knife":
            return "HIGH", "red"
        if obj == "Smartphone":
            return "MEDIUM", "blue"
        return "LOW", "green"


    def _run_loop(self):
        last_detection_present = False
        last_present_obj: Optional[str] = None

        last_frame_time = time.time()
        fps_sma = 0.0

        while not self._stop_event.is_set():
            if self._camera is None:
                break

            ok, frame = self._camera.read()
            if not ok:
                time.sleep(0.05)
                continue

            # fps calculation
            now = time.time()
            dt = now - last_frame_time
            last_frame_time = now
            inst_fps = 1.0 / dt if dt > 1e-6 else 0.0
            fps_sma = fps_sma * 0.9 + inst_fps * 0.1

            t0 = time.time()
            results = self._model.predict(frame, conf=self.conf, verbose=False)
            t1 = time.time()

            result0 = results[0]
            annotated = result0.plot()

            inference_ms = (t1 - t0) * 1000.0

            # Determine current object / confidence / detection count
            detected_obj = "SAFE"
            best_conf = 0.0

            # ultralytics gives boxes in xyxy with cls + conf
            if getattr(result0, "boxes", None) is not None and result0.boxes is not None:
                # result0.boxes.cls is tensor
                classes = result0.boxes.cls
                confs = result0.boxes.conf
                if len(classes) > 0:
                    # choose max confidence
                    idx = int(np.argmax(confs.cpu().numpy()))
                    cls_id = int(classes[idx].cpu().numpy())
                    detected_obj = self._class_name(cls_id)
                    best_conf = float(confs[idx].cpu().numpy())

            threat, _color = self._threat_for(detected_obj)

            with self._lock:
                self._latest_detection = DetectionSummary(
                    current_object=detected_obj if detected_obj != "SAFE" else "SAFE",
                    confidence=best_conf,
                    threat_level=threat,
                    inference_time_ms=inference_ms,
                    fps=fps_sma,
                    detection_count=self._latest_detection.detection_count,
                    last_detection_time=self._latest_detection.last_detection_time,
                )

                self._latest_annotated_bgr = annotated

                # If recording is active, write frames into the VideoWriter.
                if self._recording_writer is not None:
                    try:
                        self._recording_writer.write(annotated)
                    except Exception:
                        pass

                ret, buffer = cv2.imencode(".jpg", annotated)
                if ret:
                    self._latest_jpeg = buffer.tobytes()


            # Automatic notifications + events on knife/smartphone detection
            is_suspicious = detected_obj in ("Knife", "Smartphone")
            now_ts = time.time()


            with self._lock:
                # Increase detection count when suspicious object appears
                # Note: WhatsApp cooldown is enforced inside whatsapp_sender_phase2.py.
                if is_suspicious and not last_detection_present:
                    # new detection event
                    self._latest_detection.detection_count += 1

                    self._latest_detection.last_detection_time = now_ts

                    stamp = time.localtime(now_ts)
                    stamp_str = time.strftime("%Y-%m-%d %H:%M:%S", stamp)


                    det_item = {
                        "time": stamp_str,
                        "object": detected_obj,
                        "confidence": best_conf * 100.0,
                        "status": detected_obj,
                        "camera": "Camera 1",
                        "screenshot": self._last_screenshot_path,
                        "recording": self._last_recording_path,
                    }
                    self._recent_detections.insert(0, det_item)
                    self._recent_detections = self._recent_detections[:50]

                    kind = "danger" if detected_obj in ("Knife", "Smartphone") else "info"
                    self._push_notification(f"{detected_obj} Detected", f"{detected_obj} detected", kind=kind)

                    # Automatic screenshot on Knife/Smartphone detection with cooldown
                    if self._should_capture_auto_screenshot_locked(now_ts=now_ts):
                        # capture immediately using annotated frame
                        self._capture_screenshot_from_frame_locked(annotated)

                    # Trigger WhatsApp alert asynchronously (never block inference loop)
                    try:
                        # Lazy import to avoid any dependency cost when not needed.
                        from whatsapp_sender_phase2 import SENDER as _WA_SENDER

                        # Use the latest screenshot path if available; else fall back to text-only.
                        _WA_SENDER.send_async(
                            obj=detected_obj,
                            confidence_pct=(best_conf * 100.0),
                            screenshot_path=self._last_screenshot_path,
                            timestamp_str=stamp_str,
                        )
                    except Exception:
                        # No crash: WhatsApp is best-effort.
                        pass

                    # Automatic recording mode: record a short clip whenever a suspicious event starts.
                    if self._auto_recording_enabled:
                        if not self._recording:
                            ok, _msg = self._start_recording_locked(manual=False)
                            if ok:
                                self._auto_recording_end_ts = now_ts + float(self._auto_recording_clip_seconds)
                        else:
                            # If already recording, extend end time to ensure minimum clip coverage.
                            self._auto_recording_end_ts = max(
                                self._auto_recording_end_ts,
                                now_ts + float(self._auto_recording_clip_seconds),
                            )




                # Stop an auto-recording clip when its time is up.
                if self._recording and self._auto_recording_enabled and self._auto_recording_end_ts > 0:
                    if now_ts >= self._auto_recording_end_ts:
                        self._auto_recording_end_ts = 0.0
                        self._stop_recording_locked(graceful=True)

            last_detection_present = is_suspicious
            last_present_obj = detected_obj


        # ensure recording stops if loop exits
        with self._lock:
            self._stop_recording_locked(graceful=True)

    def _capture_screenshot_from_frame_locked(self, frame_bgr: np.ndarray):
        now = time.localtime()
        stamp = time.strftime("%Y%m%d_%H%M%S", now)
        filename = f"screenshot_{stamp}.jpg"
        path = str(self.output_dir_screenshots / filename)
        ok = cv2.imwrite(path, frame_bgr)
        if not ok:
            return

        self._screenshot_count_total += 1
        self._screenshot_count_today += 1
        self._last_screenshot_path = path
        item = {"path": path, "filename": filename, "timestamp": stamp}
        self._recent_screenshots.insert(0, item)
        self._push_notification("Screenshot Saved", "Screenshot Saved")

