import numpy as np
import scipy.signal as sp

def extract_features(frame, fs):
    """
    Returns:
        - RMS energy
        - High-frequency energy (>1 kHz)
    """
    rms = np.sqrt(np.mean(frame ** 2))

    freqs, Pxx = sp.welch(frame, fs, nperseg=512)
    hf_energy = np.sum(Pxx[freqs > 1000])

    return rms, hf_energy

