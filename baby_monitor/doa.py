import numpy as np
import pyroomacoustics as pra
from scipy.signal import stft

def estimate_doa_srp(audio, fs, mic_positions, frame_len=1024, hop=512):
    """
    audio: np.ndarray (samples, channels)
    Returns estimated azimuth in degrees.
    """

    azimuth_grid = np.linspace(0, 360, 360)  # 1° resolution

    X = []
    for ch in range(audio.shape[1]):
        f, t, X_ch = stft(audio[:, ch], fs, nperseg=frame_len, noverlap=frame_len-hop)
        X.append(X_ch)
    X = np.array(X)  # shape (mics, freq, frames)

    doa = pra.doa.SRP(
        L=mic_positions,
        fs=fs,
        nfft=frame_len,
        azimuth=azimuth_grid,
    )
    doa.locate_sources(X)

    return float(doa.azimuth_recon)

