import os
from pathlib import Path
from flask import jsonify, request, send_file

from camera import (
    start_camera,
    stop_camera,
    start_recording,
    stop_recording,
    capture_screenshot,
    status,
    recent_detections,
    recent_recordings,
    recent_screenshots,
    pop_notifications,
    reset_statistics,
    recording_status,
    set_auto_recording_enabled,
    auto_recording_status,
)


BASE_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = BASE_DIR / "recordings"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"


def _json_ok(data=None, message=None, **extra):
    payload = {"ok": True}
    if message is not None:
        payload["message"] = message
    if data is not None:
        payload["data"] = data
    payload.update(extra)
    return payload



def _safe_join(dir_path: Path, filename: str) -> Path:
    # Prevent path traversal by allowing only basename
    filename = os.path.basename(filename)
    return dir_path / filename


def register_phase2_routes(app):
    def _json_fail(message: str, e: Exception, status_code: int = 500):
        return jsonify({"ok": False, "message": message, "error": str(e)}), status_code

    @app.get("/get_status")
    def api_get_status():
        try:
            return jsonify(_json_ok(status()))
        except Exception as e:
            return _json_fail("Failed to get status", e)

    @app.get("/get_recording_status")
    def api_get_recording_status():
        try:
            return jsonify(_json_ok(recording_status()))
        except Exception as e:
            return _json_fail("Failed to get recording status", e)

    @app.get("/get_recent_detections")
    def api_get_recent_detections():
        try:
            return jsonify(_json_ok(recent_detections()))
        except Exception as e:
            return _json_fail("Failed to get recent detections", e)

    @app.get("/get_recent_recordings")
    def api_get_recent_recordings():
        try:
            return jsonify(_json_ok(recent_recordings()))
        except Exception as e:
            return _json_fail("Failed to get recent recordings", e)

    @app.get("/get_recent_screenshots")
    def api_get_recent_screenshots():
        try:
            return jsonify(_json_ok(recent_screenshots()))
        except Exception as e:
            return _json_fail("Failed to get recent screenshots", e)

    @app.post("/start_camera")
    def api_start_camera():
        try:
            ok, msg = start_camera()
            return jsonify(_json_ok(message=msg, started=ok))
        except Exception as e:
            return _json_fail("Failed to start camera", e)

    @app.post("/stop_camera")
    def api_stop_camera():
        try:
            ok, msg = stop_camera()
            return jsonify(_json_ok(message=msg, stopped=ok))
        except Exception as e:
            return _json_fail("Failed to stop camera", e)

    @app.post("/start_recording")
    def api_start_recording():
        try:
            ok, msg = start_recording()
            return jsonify(_json_ok(message=msg, started=ok))
        except Exception as e:
            return _json_fail("Failed to start recording", e)

    @app.post("/stop_recording")
    def api_stop_recording():
        try:
            ok, msg = stop_recording()
            return jsonify(_json_ok(message=msg, stopped=ok))
        except Exception as e:
            return _json_fail("Failed to stop recording", e)

    @app.post("/capture_screenshot")
    def api_capture_screenshot():
        try:
            ok, msg, path = capture_screenshot()
            return jsonify(_json_ok(message=msg, saved=ok, path=path))
        except Exception as e:
            return _json_fail("Failed to capture screenshot", e)

    @app.get("/notifications")
    def api_notifications():
        try:
            return jsonify(_json_ok(pop_notifications()))
        except Exception as e:
            return _json_fail("Failed to fetch notifications", e)

    @app.post("/reset_statistics")
    def api_reset_statistics():
        try:
            res = reset_statistics()
            return jsonify(_json_ok(res))
        except Exception as e:
            return _json_fail("Failed to reset statistics", e)

    @app.post("/set_auto_recording")
    def api_set_auto_recording():
        try:
            payload = request.get_json(silent=True) or {}
            enabled = bool(payload.get("enabled", False))
            ok, msg = set_auto_recording_enabled(enabled)
            return jsonify(_json_ok(message=msg, enabled=enabled, updated=ok))
        except Exception as e:
            return _json_fail("Failed to update auto recording", e)

    @app.get("/get_auto_recording_status")
    def api_get_auto_recording_status():
        try:
            return jsonify(_json_ok(auto_recording_status()))
        except Exception as e:
            return _json_fail("Failed to get auto recording status", e)


    @app.get("/download_recording")
    def api_download_recording():
        try:
            filename = request.args.get("filename")
            if not filename:
                return jsonify({"ok": False, "error": "filename is required"}), 400
            p = _safe_join(RECORDINGS_DIR, filename)
            if not p.exists():
                return jsonify({"ok": False, "error": "file not found"}), 404
            return send_file(str(p), as_attachment=True)
        except Exception as e:
            return _json_fail("Failed to download recording", e)

    @app.get("/download_screenshot")
    def api_download_screenshot():
        try:
            filename = request.args.get("filename")
            if not filename:
                return jsonify({"ok": False, "error": "filename is required"}), 400
            p = _safe_join(SCREENSHOTS_DIR, filename)
            if not p.exists():
                return jsonify({"ok": False, "error": "file not found"}), 404
            return send_file(str(p), as_attachment=True)
        except Exception as e:
            return _json_fail("Failed to download screenshot", e)

    @app.get("/open_recordings")
    def api_open_recordings():
        try:
            return jsonify(_json_ok({"path": str(RECORDINGS_DIR.resolve())}))
        except Exception as e:
            return _json_fail("Failed to open recordings", e)

    @app.get("/open_screenshots")
    def api_open_screenshots():
        try:
            return jsonify(_json_ok({"path": str(SCREENSHOTS_DIR.resolve())}))
        except Exception as e:
            return _json_fail("Failed to open screenshots", e)



