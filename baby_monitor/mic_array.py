import numpy as np

def get_mic_positions():
    """
    Example 4-mic linear array.
    Replace with your real microphone geometry.
    Returns array shape (2, M) or (3, M).
    """


    return np.array([
        [1e-18, 2e-18, 1e-18, 3e-18],  # x-coordinates
        [-0.03, -0.01, 0.01, 0.03],  # y-coordinates
    ])

