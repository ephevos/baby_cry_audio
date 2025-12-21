import numpy as np
import sounddevice as sd
import soundfile as sf
from datetime import datetime
import requests
import time

from collections import deque

from baby_monitor.mic_array import get_mic_positions
#from baby_monitor.doa import estimate_doa_srp
from baby_monitor.beamformer import STFTDelayAndSumStreaming
from baby_monitor.filtering import highpass
from baby_monitor.features import extract_features
from baby_monitor.detector import CryDetector


PUSHOVER_USER_KEY="u61estam1ocv5nbhcjq31xth8ozc6a"
PUSHOVER_APP_TOKEN="aq1h2kfrfd49ai3krd8xx839b1irrt"

def send_pushover(message, title="Baby monitor"):
    payload = {
        "token": PUSHOVER_APP_TOKEN,
        "user": PUSHOVER_USER_KEY,
        "title": title,
        "message": message,
        "sound": "echo",
        "priority": 2,      # 🔥 Emergency
        "retry": 30,        # repeat every 30s
        "expire": 120      # stop after 10 minutes
    }

    r = requests.post(
        "https://api.pushover.net/1/messages.json",
        data=payload,
        timeout=5
    )
    r.raise_for_status()


# send_pushover("baby cry started")

FS = 16000
N_MICS = 4
FRAME_LEN = 1024
hop_value = 1024

TARGET_RMS = 0.05  # desired RMS level
EPS = 1e-9         # to avoid division by zero

def normalize_chunk(chunk, target_rms=TARGET_RMS):

    # Compute gain factor
    gain = 50
    # Apply gain and clip
    return np.clip(chunk * gain, -1.0, 1.0)

def find_input_device(name_substring):

    for i, dev in enumerate(sd.query_devices()):
        if name_substring in dev['name'] and dev['max_input_channels'] > 0:
            return i
    raise RuntimeError(f"Input device '{name_substring}' not found")


def main():
    devices = sd.query_devices()
    print(devices)
    mic_positions = get_mic_positions()

    #   if 'Built-in Microphone' == devices[sd.default.device[0]]['name']:
    N_MICS = 4
    device_index = find_input_device("USB Camera-B4.09.24.1")
    print("Using input device:", device_index)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_writer = sf.SoundFile(
        f"debug_raw_{timestamp}.wav",
        mode="w",
        samplerate=FS,
        channels=N_MICS,
        subtype="FLOAT"
    )

    bf_writer = sf.SoundFile(
        f"debug_beamformed_{timestamp}.wav",
        mode="w",
        samplerate=FS,
        channels=1,
        subtype="FLOAT"
    )

    if False: #N_MICS > 1:
        # -----------------------------------------------------
        # 1. Record snippet for DOA
        # -----------------------------------------------------
        print("Recording snippet for DOA estimation...")
        snippet = sd.rec(int(2 * FS), samplerate=FS, channels=N_MICS)
        sd.wait()


        doa = 0 #estimate_doa_srp(snippet, FS, mic_positions)
        print(f"Estimated DOA: {doa:.1f}°")
    else:
        doa = 0


    bf = STFTDelayAndSumStreaming(
        mic_positions=mic_positions,
        fs=16000,
        doa_deg=doa,
        nfft=1024,
        hop=hop_value
    )

    # -----------------------------------------------------
    # 2. Cry detector
    # -----------------------------------------------------
    detector = CryDetector()

    print("Starting monitoring... Press Ctrl+C to stop.")


    # -----------------------------------------------------
    # 3. Real-time callback
    # -----------------------------------------------------
    def callback(indata, frames, time, status):
            if status:
                print(status)

                # Save raw input (exactly what sounddevice delivers)
            raw_writer.write(indata.copy())
        # buf.extend(indata[:, :N_MICS])
        #
        # if len(buf) == FRAME_LEN:
            frame = indata[:, :N_MICS]
            # frame = np.array(buf)  # shape (samples, mics)

            # Beamform
            if N_MICS == 1:
                mono = frame.copy()
            elif N_MICS == 4:
                mono = np.sum(frame, axis=1)
            else:
                if frame.shape[0] < hop_value:
                    # zero-pad last chunk
                    pad = np.zeros((hop_value - frame.shape[0], frame.shape[1]))
                    chunk = np.vstack([frame, pad])
                mono = bf.process_chunk(frame)  # length hop
            # optional clipping / normalization
            mono = np.clip(mono, -1.0, 1.0)
            # f.write(y.astype(np.float32))

            # Normalize chunk RMS
            mono = normalize_chunk(mono)

            # Save processed mono
            bf_writer.write(mono.reshape(-1, 1))

            # Filter
            mono = highpass(mono, FS).squeeze()

            # Features
            rms, hf = extract_features(mono, FS)

            # Detection
            if detector.update(rms, hf):
                print("🔥 BABY CRYING DETECTED!")
                send_pushover("Pol esta llorando!")
            else:
                print(f"rms={rms:.3f}, hf={hf:.3e}")

    # -----------------------------------------------------
    # 4. Run audio stream
    # -----------------------------------------------------
    try:
        with sd.InputStream(
            device=device_index,
            samplerate=FS,
            blocksize=hop_value,
            channels=N_MICS,
            callback=callback
        ):
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        raw_writer.close()
        bf_writer.close()


if __name__ == "__main__":
    main()


