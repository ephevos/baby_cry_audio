import threading
import time
from flask import Flask, Response, render_template_string, request, jsonify
import subprocess
import sounddevice as sd
import soundfile as sf
import numpy as np
from datetime import datetime
import requests

from baby_monitor.mic_array import get_mic_positions
from baby_monitor.beamformer import STFTDelayAndSumStreaming
from baby_monitor.filtering import highpass
from baby_monitor.features import extract_features
from baby_monitor.detector import CryDetector

# -------------------------
# Pushover config
# -------------------------
PUSHOVER_USER_KEY = "u61estam1ocv5nbhcjq31xth8ozc6a"
PUSHOVER_APP_TOKEN = "aq1h2kfrfd49ai3krd8xx839b1irrt"

def send_pushover(message, title="Baby monitor"):
    payload = {
        "token": PUSHOVER_APP_TOKEN,
        "user": PUSHOVER_USER_KEY,
        "title": title,
        "message": message,
        "sound": "echo",
        "priority": 2,
        "retry": 30,
        "expire": 120
    }
    try:
        requests.post("https://api.pushover.net/1/messages.json", data=payload, timeout=5)
    except Exception as e:
        print("Pushover error:", e)

# -------------------------
# Audio config
# -------------------------
FS = 16000
N_MICS = 4
hop_value = 1024

latest_alert = False
alert_lock = threading.Lock()
detector_running = False
detector_lock = threading.Lock()
debug_raw = False
debug_bf = False

def normalize_chunk(chunk, target_rms=0.05):
    gain = 50
    return np.clip(chunk * gain, -1.0, 1.0)

def find_input_device(name_substring):
    for i, dev in enumerate(sd.query_devices()):
        if name_substring in dev['name'] and dev['max_input_channels'] > 0:
            return i
    raise RuntimeError(f"Input device '{name_substring}' not found")

# -------------------------
# Flask app
# -------------------------
app = Flask(__name__)

# -------------------------
# Video streaming
# -------------------------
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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    buffer = b""
    while True:
        chunk = proc.stdout.read(4096)
        buffer += chunk
        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9")
        if start != -1 and end != -1 and end > start:
            frame = buffer[start:end+2]
            buffer = buffer[end+2:]
            with frame_lock:
                latest_frame = frame

threading.Thread(target=camera_worker, daemon=True).start()

def generate_video():
    while True:
        with frame_lock:
            frame = latest_frame
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                + frame +
                b"\r\n"
            )
        time.sleep(1/15)

@app.route("/video")
def video():
    return Response(generate_video(), mimetype="multipart/x-mixed-replace; boundary=frame")

# -------------------------
# Baby detector thread
# -------------------------
def baby_detector_worker():
    global latest_alert, detector_running, debug_raw, debug_bf

    mic_positions = get_mic_positions()
    doa = 0
    bf = STFTDelayAndSumStreaming(mic_positions, FS, doa_deg=doa, nfft=1024, hop=hop_value)
    detector = CryDetector()

    device_index = find_input_device("USB Camera-B4.09.24.1")

    if debug_raw:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_writer = sf.SoundFile(f"debug_raw_{timestamp}.wav", mode="w", samplerate=FS, channels=N_MICS, subtype="FLOAT")
    else:
        raw_writer = None

    if debug_bf:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bf_writer = sf.SoundFile(f"debug_beamformed_{timestamp}.wav", mode="w", samplerate=FS, channels=1, subtype="FLOAT")
    else:
        bf_writer = None

    def callback(indata, frames, time, status):
        global latest_alert
        nonlocal detector, bf
        if status:
            print(status)

        if raw_writer:
            raw_writer.write(indata.copy())

        frame = indata[:, :N_MICS]
        if N_MICS == 1:
            mono = frame[:,0]
        else:
            mono = np.sum(frame, axis=1)
        mono = np.clip(mono, -1.0, 1.0)
        mono = normalize_chunk(mono)

        if bf_writer:
            bf_writer.write(mono.reshape(-1,1))

        mono = highpass(mono, FS).squeeze()
        rms, hf = extract_features(mono, FS)

        alert = detector.update(rms, hf)
        if alert:
            print("🔥 BABY CRYING DETECTED!")
            send_pushover("Pol esta llorando!")
            with alert_lock:
                latest_alert = alert
        else:
            print(f"rms={rms:.3f}, hf={hf:.3e}")

    with sd.InputStream(device=device_index, samplerate=FS, blocksize=hop_value, channels=N_MICS, callback=callback):
        while detector_running:
            sd.sleep(500)

    if raw_writer:
        raw_writer.close()
    if bf_writer:
        bf_writer.close()

# -------------------------
# Web UI
# -------------------------
HTML = """
<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baby Monitor</title>
<style>
body { font-family: sans-serif; text-align: center; transition: background 0.5s; }
img { width: 100%; max-width: 640px; border-radius: 12px; }
button { padding: 10px 20px; font-size: 16px; margin: 5px; }
</style>
<script>
let alert_state = false;

function startDetector() { fetch('/start', {method: 'POST'}); }
function stopDetector() { fetch('/stop', {method: 'POST'}); }
function resetAlert() { fetch('/reset', {method: 'POST'}); }
function toggleDebugRaw() { fetch('/debug_raw', {method: 'POST'}); }
function toggleDebugBF() { fetch('/debug_bf', {method: 'POST'}); }

async function updateStatus() {
    const resp = await fetch('/status');
    const data = await resp.json();
    const alert = data.alert;
    const running = data.running;
    const debug_raw = data.debug_raw;
    const debug_bf = data.debug_bf;

    // Background color logic
    if (alert) {
        document.body.style.background = 'red';
    } else if (running) {
        document.body.style.background = 'green';
    } else {
        document.body.style.background = 'white';
    }

    // Set checkbox states
    document.getElementById('debugRaw').checked = debug_raw;
    document.getElementById('debugBF').checked = debug_bf;

    setTimeout(updateStatus, 500);
}

async function toggleDebugRaw() {
    await fetch('/debug_raw', {method:'POST'});
}

async function toggleDebugBF() {
    await fetch('/debug_bf', {method:'POST'});
}

window.onload = updateStatus;
</script>
</head>
<body>
<h2>👶 Baby Monitor</h2>
<img src="/video">
<br>
<button onclick="startDetector()">Start Detector</button>
<button onclick="stopDetector()">Stop Detector</button>
<button onclick="resetAlert()">Reset Alert</button>
<br>
<label>
  <input type="checkbox" id="debugRaw" onclick="toggleDebugRaw()">
  Debug Raw WAV
</label>

<label>
  <input type="checkbox" id="debugBF" onclick="toggleDebugBF()">
  Debug Beamformed WAV
</label>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

# -------------------------
# Detector control endpoints
# -------------------------
@app.route("/status")
def status():
    with alert_lock, detector_lock:
        return jsonify({
            "alert": latest_alert,
            "running": detector_running,
            "debug_raw": debug_raw,
            "debug_bf": debug_bf
        })

@app.route("/start", methods=["POST"])
def start_detector():
    global detector_running
    with detector_lock:
        if not detector_running:
            detector_running = True
            threading.Thread(target=baby_detector_worker, daemon=True).start()
    return "OK"

@app.route("/stop", methods=["POST"])
def stop_detector():
    global detector_running
    with detector_lock:
        detector_running = False
    return "OK"

@app.route("/reset", methods=["POST"])
def reset_alert():
    global latest_alert
    with alert_lock:
        latest_alert = False
    return "OK"

@app.route("/debug_raw", methods=["POST"])
def toggle_debug_raw():
    global debug_raw
    debug_raw = not debug_raw
    return jsonify({"debug_raw": debug_raw})

@app.route("/debug_bf", methods=["POST"])
def toggle_debug_bf():
    global debug_bf
    debug_bf = not debug_bf
    return jsonify({"debug_bf": debug_bf})

# -------------------------
# Run Flask
# -------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)
