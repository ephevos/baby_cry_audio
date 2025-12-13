import scipy.signal as sp

def highpass(signal, fs, cutoff=300):
    sos = sp.butter(4, cutoff / (fs / 2), btype='highpass', output='sos')
    return sp.sosfilt(sos, signal)

