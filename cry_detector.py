#!/usr/bin/env python3
import threading
import time
import json
import subprocess
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
import requests
from flask import Flask, Response, render_template_string, request, jsonify

from baby_monitor.mic_array import get_mic_positions
from baby_monitor.filtering import highpass
from baby_monitor.features import extract_features
from baby_monitor.detector import CryDetector

# =========================================================
# CONFIG
# =========================================================
FS = 16000
N_MICS = 4
HOP = 1024
CONFIG_FILE = "detector_config.json"

PUSHOVER_USER_KEY = "u61estam1ocv5nbhcjq31xth8ozc6a"
PUSHOVER_APP_TOKEN = "aq1h2kfrfd49ai3krd8xx839b1irrt"

# =========================================================
# GLOBAL STATE (shared between threads)
# =========================================================
detector_running = False
latest_alert = False
latest_avg_rms = 0.0
latest_avg_hf = 0.0

debug_raw = False
debug_bf = False

detector = None

alert_lock = threading.Lock()
detector_lock = threading.Lock()

# =========================================================
# UTILITIES
# =========================================================
def send_pushover(message, title="Baby monitor"):
    payload = {
        "token": PUSHOVER_APP_TOKEN,
        "user": PUSHOVER_USER_KEY,
        "title": title,
        "message": message,
        "sound": "echo",
        "priority": 2,
        "retry": 30,
        "expire": 120,
    }
    try:
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data=payload,
            timeout=5,
        )
    except Exception as e:
        print("Pushover error:", e)


def load_config():
    try:
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        cfg = {"rms_th": 0.02, "hf_th": 1e-4}
        save_config(cfg)
        return cfg


def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


def normalize_chunk(x):
    gain = 50.0
    return np.clip(x * gain, -1.0, 1.0)


def find_input_device(name_substring):
    for i, dev in enumerate(sd.query_devices()):
        if name_substring in dev["name"] and dev["max_input_channels"] > 0:
            return i
    raise RuntimeError(f"Input device '{name_substring}' not found")

# =========================================================
# VIDEO STREAMING (FFMPEG → MJPEG)
# =========================================================
latest_frame = None
frame_lock = threading.Lock()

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
        if not chunk:
            continue
        buffer += chunk

        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9")
        if start != -1 and end != -1 and end > start:
            frame = buffer[start:end+2]
            buffer = buffer[end+2:]
            with frame_lock:
                latest_frame = frame


def generate_video():
    while True:
        with frame_lock:
            frame = latest_frame
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                + frame + b"\r\n"
            )
        time.sleep(1/15)


cfg = load_config()

threading.Thread(target=camera_worker, daemon=True).start()

# =========================================================
# AUDIO DETECTOR THREAD
# =========================================================
def baby_detector_worker():
    global detector, latest_alert, latest_avg_rms, latest_avg_hf, cfg

    detector = CryDetector(
        rms_th=cfg["rms_th"],
        hf_th=cfg["hf_th"]
    )

    device_index = find_input_device("USB Camera-B4.09.24.1")

    raw_writer = None
    bf_writer = None

    if debug_raw:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_writer = sf.SoundFile(
            f"debug_raw_{ts}.wav", "w", FS, N_MICS, subtype="FLOAT"
        )

    if debug_bf:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bf_writer = sf.SoundFile(
            f"debug_bf_{ts}.wav", "w", FS, 1, subtype="FLOAT"
        )

    def callback(indata, frames, time_info, status):
        global latest_alert, latest_avg_rms, latest_avg_hf

        if status:
            print(status)

        if raw_writer:
            raw_writer.write(indata.copy())

        mono = np.sum(indata[:, :N_MICS], axis=1)
        mono = normalize_chunk(mono)

        if bf_writer:
            bf_writer.write(mono.reshape(-1, 1))

        mono = highpass(mono, FS)
        rms, hf = extract_features(mono, FS)

        alert, avg_rms, avg_hf = detector.update(rms, hf)

        with alert_lock:
            if alert:
                latest_alert = True
                latest_avg_rms = avg_rms
                latest_avg_hf = avg_hf

        if alert:
            print("🔥 BABY CRYING DETECTED!")
            send_pushover(
                f"Pol está llorando\nRMS={avg_rms:.3f}\nHF={avg_hf:.3e}"
            )

    with sd.InputStream(
        device=device_index,
        samplerate=FS,
        blocksize=HOP,
        channels=N_MICS,
        callback=callback,
    ):
        while detector_running:
            sd.sleep(500)

    if raw_writer:
        raw_writer.close()
    if bf_writer:
        bf_writer.close()

# =========================================================
# FLASK WEB APP
# =========================================================
app = Flask(__name__)

HTML = """
<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baby Monitor</title>
<style>
body { font-family: sans-serif; text-align: center; transition: background 0.5s; }
img { width: 100%; max-width: 640px; border-radius: 12px; }
button { padding: 10px 20px; margin: 5px; }
</style>
<script>
let thresholdsInitialized = false;
async function updateStatus() {
  const r = await fetch('/status');
  const d = await r.json();

  if (d.alert) document.body.style.background = 'red';
  else if (d.running) document.body.style.background = 'green';
  else document.body.style.background = 'white';

  document.getElementById('debugRaw').checked = d.debug_raw;
  document.getElementById('debugBF').checked = d.debug_bf;

  if (!thresholdsInitialized) {
    if (d.rms_th && d.hf_th) {  // only overwrite if non-zero
        document.getElementById('rms_th').value = d.rms_th;
        document.getElementById('hf_th').value = d.hf_th;
        thresholdsInitialized = true;
    }
  }

  if (d.alert)
    document.getElementById('stats').innerText =
      `Alert RMS=${d.avg_rms.toFixed(3)}, HF=${d.avg_hf.toExponential(2)}`;
  else
    document.getElementById('stats').innerText = '';

  setTimeout(updateStatus, 500);
}

function post(url) { fetch(url, {method:'POST'}); }

function applyThresholds() {
  fetch('/set_thresholds', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({
      rms_th: document.getElementById('rms_th').value,
      hf_th: document.getElementById('hf_th').value
    })
  });
}

window.onload = updateStatus;
</script>
</head>
<body>
<h2>👶 Baby Monitor</h2>
<img src="/video">
<br>
<button onclick="post('/start')">Start</button>
<button onclick="post('/stop')">Stop</button>
<button onclick="post('/reset')">Reset Alert</button>
<br>
<label><input type="checkbox" id="debugRaw" onclick="post('/debug_raw')"> Debug Raw WAV</label>
<label><input type="checkbox" id="debugBF" onclick="post('/debug_bf')"> Debug BF WAV</label>
<br>
<label>RMS threshold:
  <input type="number" step="0.001" id="rms_th" value="{{ rms_th }}">
</label>
<br>
<label>HF threshold:
  <input type="number" step="0.00001" id="hf_th" value="{{ hf_th }}">
</label>
<br>
<button onclick="applyThresholds()">Apply</button>
<br>
<p id="stats"></p>
</body>
</html>
"""

@app.route("/")
def index():
    cfg = load_config()
    return render_template_string(HTML, rms_th=cfg["rms_th"], hf_th=cfg["hf_th"])

@app.route("/video")
def video():
    return Response(generate_video(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    with alert_lock:
        if detector:
            rms_th, hf_th = detector.get_thresholds()
        else:
            # use cfg loaded at startup
            rms_th, hf_th = cfg["rms_th"], cfg["hf_th"]
        return jsonify(
            alert=latest_alert,
            running=detector_running,
            avg_rms=latest_avg_rms,
            avg_hf=latest_avg_hf,
            rms_th=rms_th,
            hf_th=hf_th,
            debug_raw=debug_raw,
            debug_bf=debug_bf,
        )

@app.route("/start", methods=["POST"])
def start():
    global detector_running
    with detector_lock:
        if not detector_running:
            detector_running = True
            threading.Thread(target=baby_detector_worker, daemon=True).start()
    return "OK"

@app.route("/stop", methods=["POST"])
def stop():
    global detector_running
    detector_running = False
    return "OK"

@app.route("/reset", methods=["POST"])
def reset():
    global latest_alert
    with alert_lock:
        latest_alert = False
    return "OK"

@app.route("/debug_raw", methods=["POST"])
def toggle_raw():
    global debug_raw
    debug_raw = not debug_raw
    return "OK"

@app.route("/debug_bf", methods=["POST"])
def toggle_bf():
    global debug_bf
    debug_bf = not debug_bf
    return "OK"

@app.route("/set_thresholds", methods=["POST"])
def set_thresholds():
    data = request.json
    rms_th = float(data["rms_th"])
    hf_th = float(data["hf_th"])
    detector.set_thresholds(rms_th, hf_th)
    cfg["rms_th"], cfg["hf_th"] = rms_th, hf_th
    save_config(cfg)
    return "OK"

# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)
