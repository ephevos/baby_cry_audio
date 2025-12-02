import alsaaudio
import numpy as np
import soundfile as sf
import webrtcvad
import time
import pyroomacoustics as pra


class DSP:
    doa_buffer = None
    vad = None
    RATE = 16000
    frame_duration_ms = 240
    c = 343
    nfft = 2048
    hop_size = nfft // 2
    doa_method = 'SRP'
    index1 = 0
    index2 = 0
    az = 0
    dec_vec = []

    R = np.array([
        [1e-18, 2e-18, 1e-18, 3e-18],
        [-0.03, -0.01, 0.01, 0.03]
    ])

    def __init__(self):
        self.vad = webrtcvad.Vad(3)
        # === Create DOA object ===
        self.doa = pra.doa.algorithms[self.doa_method](self.R, self.RATE, self.nfft, c=self.c)
        self.frame_duration_doa = int(self.RATE * self.frame_duration_ms / 1000)

    def process_frame(self, data, length, sampling_rate):
        vad_data = data[:,0].tobytes()
        self.dec_vec.append(self.vad.is_speech(vad_data, sampling_rate))

        if self.doa_buffer is None:
            self.doa_buffer = data
        else:
            self.doa_buffer = np.concatenate((self.doa_buffer, data), axis=0)

        self.index1 += len(data)


        if self.index2+self.frame_duration_doa < self.index1:


            frame = self.doa_buffer[self.index2:self.index2+self.frame_duration_doa][:,:].copy()
            self.index2 += self.frame_duration_doa

            final_dec = np.median(self.dec_vec, axis=0)
            self.dec_vec = []

            if final_dec:

                X = np.zeros((4, self.nfft//2 + 1, 1), dtype=np.complex64)

                for ch in range(4):
                    sig = frame[ch]

                    # Truncate or pad to nfft
                    if sig.shape[0] >= self.nfft:
                        sig = sig[:self.nfft]
                    elif sig.shape[0] < self.nfft:
                        padded = np.zeros(self.nfft)
                        padded[:sig.shape[0]] = sig
                        sig = padded

                    # Apply window
                    windowed = sig * np.hanning(self.nfft)

                    # Compute FFT
                    X[ch, :, 0] = np.fft.rfft(windowed, n=self.nfft)

                # Estimate DOA

                self.doa.locate_sources(X)
                az = np.degrees(self.doa.azimuth_recon[0]) if self.doa.azimuth_recon.size else None


                if az >= 90 and az <= 180:
                    az = az - 90
                elif az >= 180 and az <= 270:
                    az = 270 - az
                elif az >= 270 and az <= 360:
                    az = 270 - az
                elif az < 90:
                    az = -90 + az

                self.az = az

                print(f"{az} angle")



dsp = DSP()

# --- Configuration ---
CARD = 'hw:1,0'
CHANNELS = 4
RATE = 16000
FORMAT = alsaaudio.PCM_FORMAT_S16_LE
PERIOD_SIZE = 160  # 10ms of audio at 16kHz
DURATION = 5       # seconds
OUTPUT_FILE = 'recorded_output.wav'

vad_frame_length = 480




# --- Setup ALSA capture ---
inp = alsaaudio.PCM(type=alsaaudio.PCM_CAPTURE,
                    mode=alsaaudio.PCM_NONBLOCK,
                    device=CARD)
inp.setchannels(CHANNELS)
inp.setrate(RATE)
inp.setformat(FORMAT)
inp.setperiodsize(PERIOD_SIZE)

print(f"Recording {DURATION} seconds of audio...")

# --- Storage buffer ---

start_time = time.time()

index1 = 0
index2 = 0

frames = None
# while time.time() - start_time < DURATION:
while True:
    length, data = inp.read()
    if length > 0:
        frame = np.frombuffer(data, dtype=np.int16).reshape(-1, CHANNELS)
        # print("Frame:", frame.T.shape)

        # dec = vad.is_speech(frame.T[0], RATE)
        if frames is None:
            frames = frame
        else:
            frames = np.concatenate((frames, frame), axis=0)

        index1 += len(frame)

        if index2+vad_frame_length < index1:
            frame_vad = frames[index2:index2+vad_frame_length][:,:].copy()
            index2 += vad_frame_length

            dsp.process_frame(frame_vad, vad_frame_length, RATE)


    else:
        time.sleep(0.010)
#
# # --- Save to WAV file ---
# full_audio = np.concatenate(frames, axis=0)  # shape: (samples, channels)
# sf.write(OUTPUT_FILE, full_audio, RATE)
# print(f"Saved {full_audio.shape[0]/RATE:.2f} seconds to {OUTPUT_FILE}")
#


