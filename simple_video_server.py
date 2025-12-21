import threading
from flask import Flask, Response, render_template_string
import subprocess
import time

latest_frame = None
lock = threading.Lock()

app = Flask(__name__)

def camera_worker():
    global latest_frame

    cmd = [
        "ffmpeg",
        "-f", "v4l2",
        "-input_format", "yuyv422",
        "-video_size", "640x480",
        "-framerate", "15",
        "-i", "/dev/video0",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-"
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )

    buffer = b""
    while True:
        chunk = proc.stdout.read(4096)
        buffer += chunk

        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9")

        if start != -1 and end != -1 and end > start:
            frame = buffer[start:end+2]
            buffer = buffer[end+2:]

            with lock:
                latest_frame = frame

# Start camera thread once
threading.Thread(target=camera_worker, daemon=True).start()

def generate():
    while True:
        with lock:
            frame = latest_frame

        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                + frame +
                b"\r\n"
            )

        time.sleep(1 / 15)


@app.route("/video")
def video():
    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ---- WEB UI ----
HTML = """
<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baby Monitor</title>
</head>
<body>
<h2>👶 Baby Monitor</h2>
<img src="/video" style="width:100%;max-width:640px">
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

# ---- START SERVER ----
app.run(host="0.0.0.0", port=8000, threaded=True)

