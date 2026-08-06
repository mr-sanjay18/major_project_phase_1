import os
from flask import Flask, render_template, Response, redirect, request, session, url_for
from werkzeug.security import generate_password_hash, check_password_hash

from camera import (
    generate_frames,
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
 )

# Phase 1: Authentication + Dashboard shell.
# Requirement: Preserve the existing /video MJPEG streaming endpoint exactly as it is.

app = Flask(__name__)
app.secret_key = os.environ.get("SENTINELAI_SECRET_KEY", "dev-secret-change-me")


@app.route("/")
def index():
    if session.get("user"):
        return render_template(
            "dashboard.html",
            user=session.get("user"),
            model_name="YOLO Weapon Detection",
        )
    return redirect(url_for("login"))


# Preserve existing endpoint exactly (content unchanged).
@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        users = session.get("_phase1_users", {})
        user = users.get(username)
        if user and check_password_hash(user["password_hash"], password):
            session["user"] = {"username": username, "role": user.get("role", "User")}
            return redirect(url_for("dashboard"))

        return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if not username or not password:
            return render_template("register.html", error="Username and password are required")

        users = session.get("_phase1_users", {})
        if username in users:
            return render_template("register.html", error="Username already exists")

        users[username] = {
            "password_hash": generate_password_hash(password),
            "role": "User",
        }
        session["_phase1_users"] = users

        session["user"] = {"username": username, "role": "User"}
        return redirect(url_for("dashboard"))

    return render_template("register.html")


@app.route("/dashboard")
def dashboard():
    if not session.get("user"):
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        user=session.get("user"),
        model_name="YOLO Weapon Detection",
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


from phase2_routes import register_phase2_routes

register_phase2_routes(app)

if __name__ == "__main__":
    app.run(debug=True)

