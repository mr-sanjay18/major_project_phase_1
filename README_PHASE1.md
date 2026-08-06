SentinelAI — Phase 1 (UI/Auth Shell)

What was added/changed (Phase 1 only):
1) app.py
   - Added session-based auth routes:
     - /login
     - /register
     - /logout
     - /dashboard
   - Landing route / now redirects to /login unless authenticated.
   - IMPORTANT: /video endpoint remains preserved and unchanged (MJPEG streaming preserved).

2) New templates:
   - templates/login.html
   - templates/register.html
   - templates/dashboard.html

3) Updated stylesheet:
   - static/css/style.css
   - Added dark glassmorphism theme + responsive dashboard/login styling.

Notes:
- Phase 1 uses an in-memory user store stored in session (for demo/UI purposes).
- Model inference + YOLO loading remain untouched in camera.py.
- No dataset changes, no model retraining, no checkpoint replacement.

