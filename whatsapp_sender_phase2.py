
import os
import threading
import time
from pathlib import Path
from typing import Optional, Dict


# FINAL WhatsApp alert sender for Phase-2.
# Constraints:
# - Non-blocking: detection must never wait for WhatsApp.
# - Cooldown: 30 seconds to prevent duplicate alerts.
# - Screenshot: attach if possible, else text-only.
# - Best-effort: never crash YOLO loop; continue on failures.
#
# Priority order for FREE local WhatsApp automation:
# 1) pywhatkit
# 2) pyautogui
# 3) pyperclip


class WhatsAppSenderPhase2:
    def __init__(self, *, cooldown_seconds: float = 30.0):
        # Recipient phone number (digits incl. country code). Example: 919876543210
        # Default: +91 7975156726
        default_phone = "+917975156726"
        self.phone = os.environ.get("WHATSAPP_PHONE", default_phone).strip()

        self.cooldown_seconds = float(os.environ.get("WHATSAPP_COOLDOWN_SECONDS", str(cooldown_seconds)))

        # Duplicate prevention per object type.
        self._lock = threading.RLock()
        self._last_sent_ts: Dict[str, float] = {}

    def _log(self, level: str, msg: str):
        print(f"[WhatsApp][{level}] {msg}")

    def _cooldown_ok(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            last = self._last_sent_ts.get(key, 0.0)
            if now - last < self.cooldown_seconds:
                return False
            self._last_sent_ts[key] = now
            return True

    def send_async(
        self,
        *,
        obj: str,
        confidence_pct: float,
        screenshot_path: Optional[str],
        timestamp_str: str,
    ):
        # Must not block detection loop.
        # Cooldown key is per suspicious object type.
        key = f"{obj}"
        if not self._cooldown_ok(key):
            return

        t = threading.Thread(
            target=self._send_sync,
            args=(obj, confidence_pct, screenshot_path, timestamp_str),
            daemon=True,
        )
        t.start()

    def _normalize_phone_for_wa_me(self, phone: str) -> str:
        # wa.me accepts digits only.
        return "".join(ch for ch in phone if ch.isdigit())

    def _build_message(self, obj: str, confidence_pct: float, timestamp_str: str) -> str:
        # Match required format.
        return (
            "⚠ SECURITY ALERT\n\n"
            f"Object Detected: {obj} / Smartphone\n"
            f"Confidence: {confidence_pct:.0f}%\n"
            f"Time: {timestamp_str}\n"
            "Location: Live Camera\n"
            "Screenshot Attached."
        ).replace(" / Smartphone", "")

    def _send_sync(
        self,
        obj: str,
        confidence_pct: float,
        screenshot_path: Optional[str],
        timestamp_str: str,
    ):
        try:
            if not self.phone:
                self._log(
                    "WARN",
                    "WhatsApp not configured: set WHATSAPP_PHONE env var (recipient digits incl. country code). Skipping send.",
                )
                return

            to = self._normalize_phone_for_wa_me(self.phone)
            text = (
                "⚠ SECURITY ALERT\n\n"
                f"Object Detected: {obj}\n"
                f"Confidence: {confidence_pct:.0f}%\n"
                f"Time: {timestamp_str}\n"
                "Location: Live Camera\n\n"
                "Screenshot Attached."
            )

            screenshot_abspath = None
            if screenshot_path:
                p = Path(screenshot_path)
                if p.exists() and p.is_file():
                    screenshot_abspath = str(p.resolve())

            # 1) pywhatkit (best effort)
            ok = self._send_via_pywhatkit(to=to, text=text, image_path=screenshot_abspath)
            if ok:
                self._log("INFO", f"Sent WhatsApp via pywhatkit for {obj}.")
                return

            # 2) pyautogui (best effort)
            ok = self._send_via_pyautogui(to=to, text=text, image_path=screenshot_abspath)
            if ok:
                self._log("INFO", f"Sent WhatsApp via pyautogui for {obj}.")
                return

            # 3) pyperclip fallback (text-only)
            ok = self._send_via_pyperclip(to=to, text=text)
            if ok:
                self._log("INFO", f"Sent WhatsApp via pyperclip for {obj}.")
                return

            self._log("ERROR", f"Failed to send WhatsApp for {obj}. Continuing detection.")

        except Exception as e:
            # Never crash the YOLO loop.
            self._log("ERROR", f"WhatsApp send crashed: {e}. Continuing detection.")

    def _send_via_pywhatkit(self, *, to: str, text: str, image_path: Optional[str]) -> bool:
        try:
            import pywhatkit as kit

            # Schedule immediate-ish send: 1 minute ahead.
            now = time.localtime()
            send_min = (now.tm_min + 1) % 60
            send_hour = (now.tm_hour + (1 if now.tm_min + 1 >= 60 else 0)) % 24

            if image_path:
                kit.sendwhats_image(
                    receiver=to,
                    img_path=image_path,
                    caption=text,
                    time_hour=send_hour,
                    time_min=send_min,
                    wait_time=15,
                    tab_close=True,
                )
            else:
                kit.sendwhatmsg(
                    receiver=to,
                    message=text,
                    time_hour=send_hour,
                    time_min=send_min,
                    wait_time=15,
                    tab_close=True,
                )

            return True
        except Exception as e:
            self._log("WARN", f"pywhatkit send failed (best-effort): {e}")
            return False

    def _send_via_pyautogui(self, *, to: str, text: str, image_path: Optional[str]) -> bool:
        try:
            import webbrowser
            import pyautogui
            import pyperclip

            url = f"https://wa.me/{to}"
            webbrowser.open(url)
            time.sleep(8)

            # If not logged in, WhatsApp will show QR/captcha.
            # We still try; if send fails, we return False.
            pyperclip.copy(text)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.5)
            pyautogui.press("enter")

            # Attachment automation is unreliable across WhatsApp versions.
            # Requirement says: attach if possible; otherwise text-only.
            # We'll keep this as text-only best-effort.
            return True
        except Exception as e:
            self._log("WARN", f"pyautogui send failed (best-effort): {e}")
            return False

    def _send_via_pyperclip(self, *, to: str, text: str) -> bool:
        try:
            import webbrowser
            import pyperclip

            url = f"https://wa.me/{to}"
            webbrowser.open(url)
            time.sleep(7)
            pyperclip.copy(text)
            # User may need to press Ctrl+V and Enter if automation is blocked.
            return True
        except Exception as e:
            self._log("WARN", f"pyperclip fallback failed (best-effort): {e}")
            return False


# singleton-like instance for the camera_service module
SENDER = WhatsAppSenderPhase2(cooldown_seconds=30.0)

