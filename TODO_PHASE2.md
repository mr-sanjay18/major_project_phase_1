# TODO_PHASE2

- [x] Inspect Phase 2 code structure (routes, camera service, dashboard template).
- [ ] Update dashboard UI wiring (buttons/panels/spinners/toasts + live updates) in templates/dashboard.html (no UI redesign).
- [ ] Add/extend client-side JS in templates/dashboard.html (Phase 2 fragment) to call existing phase2 routes.
- [ ] Ensure notification center renders pop_notifications payload and updates newest items.
- [ ] Wire manual actions: start/stop camera, start/stop recording, capture screenshot.
- [ ] Wire auto-recording status + recording status panel.
- [ ] Implement automatic polling for: /get_status, /get_recent_detections, /get_recent_recordings, /get_recent_screenshots, /notifications.
- [ ] Validate download/open links for recordings/screenshots using existing endpoints.
- [ ] Manual verification checklist: camera lifecycle, MJPEG still works, manual recording/screenshot, auto recording, notifications, live updates.

