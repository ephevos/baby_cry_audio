import numpy as np
import soundfile as sf
import pyroomacoustics as pra
from numpy.ma.extras import average
from pyroomacoustics.doa import MUSIC
from pyroomacoustics.transform import STFT
from scipy.signal import correlate
import webrtcvad
from scipy.signal import resample_poly

import sounddevice as sd


def to_pcm_bytes(frame):
    """Converts float32 numpy audio to 16-bit PCM bytes."""
    pcm = (np.clip(frame, -1, 1) * 32768).astype(np.int16)
    return pcm.tobytes()


def callback(indata, frames, time, status):
    if status:
        print("Status:", status)
    print("Frame shape:", indata.shape)  # Should be (frames, channels)


# === Parameters ===
filename = "/home/daniel/data/derecha.wav"
# filename = "/home/daniel/data/izquierda.wav"
# filename = "/home/daniel/data/test01.wav"
device = 0
for i, d in enumerate(sd.query_devices()):
    if 'Camera-B4.09.24' in d['name']:
        device = i
        print(i, d)

sd.query_devices(device, 'input')

sd.check_input_settings(device, samplerate=16000, channels=4, dtype='int16')
# sd.default.device = ('CameraB409241', None)
# print("Recording...")
# sr = 16000
# recording = sd.rec(int(5 * sr), samplerate=sr,
#                    channels=4, dtype='int16', device=device)
# sd.wait()
# print("Done.")




frame_duration_ms = 240
c = 343
nfft = 2048
hop_size = nfft // 2
doa_method = 'SRP'
channels = 4

# === Load audio and prepare frames (you have this from before) ===
data, fs = sf.read(filename)
if data.ndim != 2 or data.shape[1] != 4:
    raise ValueError("Expected 4-channel audio")
data = data.T  # (channels, samples)

# === Slice into frames ===
frame_size = int(fs * frame_duration_ms / 1000)
num_frames = (data.shape[1] - frame_size) // hop_size + 1
frames = np.zeros((num_frames, 4, frame_size))

for i in range(num_frames):
    start = i * hop_size
    frames[i] = data[:, start:start + frame_size]

# === Mic geometry ===

mic1 = np.array([0, 0])
M = 4
d = 0.04
phi = np.pi/2

R = np.array([
    [1e-18, 2e-18, 1e-18, 3e-18],
    [-0.03, -0.01, 0.01, 0.03]
])


vad = webrtcvad.Vad(3)

# === Create DOA object ===
doa = pra.doa.algorithms[doa_method](R, fs, nfft, c=c)

# === Estimate DOA per frame ===
azimuths = []


az = 90
for i in range(num_frames):
    frame = frames[i]  # shape: (4, frame_size)

    data_16k = resample_poly(frame[0], 16000, fs)

    is_speech = []
    for xi in range(8):
        data_f = data_16k[480*xi:480*(xi+1)]
        pcm_bytes = to_pcm_bytes(data_f)
        dec = vad.is_speech(pcm_bytes, 16000)
        is_speech.append(dec)
        if dec == False:
            a3 = 0

    is_speech = np.median(is_speech, axis=0)

    if is_speech:

        X = np.zeros((4, nfft//2 + 1, 1), dtype=np.complex64)

        for ch in range(4):
            sig = frame[ch]

            # Truncate or pad to nfft
            if sig.shape[0] >= nfft:
                sig = sig[:nfft]
            elif sig.shape[0] < nfft:
                padded = np.zeros(nfft)
                padded[:sig.shape[0]] = sig
                sig = padded

            # Apply window
            windowed = sig * np.hanning(nfft)

            # Compute FFT
            X[ch, :, 0] = np.fft.rfft(windowed, n=nfft)

        # Estimate DOA

        prev_az = az

        doa.locate_sources(X)
        az = np.degrees(doa.azimuth_recon[0]) if doa.azimuth_recon.size else None


        if az >= 90 and az <= 180:
            az = az - 90
        elif az >= 180 and az <= 270:
            az = 270 - az
        elif az >= 270 and az <= 360:
            az = 270 - az
        elif az < 90:
            az = -90 + az


    else:
        az = az

    azimuths.append(az)
    print(az)

# === Results ===
print("Azimuth estimates (degrees):")

# for i in azimuths:
#     print(i)

print("\n\n"+str(average(azimuths)))
