import time
import json
from collections import deque
from threading import Lock

class CryDetector:
    """
    Cry detector with smoothing, voting, and alert statistics.
    """

    def __init__(
        self,
        rms_th=0.02,
        hf_th=1e-4,
        window_size=50,
        vote_th=0.8,
        min_alert_interval=60.0
    ):
        self.rms_th = rms_th
        self.hf_th = hf_th

        self.window_size = window_size
        self.window = deque(maxlen=window_size)
        self.rms_window = deque(maxlen=window_size)
        self.hf_window = deque(maxlen=window_size)

        self.vote_th = vote_th
        self.min_alert_interval = min_alert_interval

        self.alert_sent = False
        self.last_alert_time = 0.0

        self.lock = Lock()

    def set_thresholds(self, rms_th, hf_th):
        with self.lock:
            self.rms_th = rms_th
            self.hf_th = hf_th

    def get_thresholds(self):
        with self.lock:
            return self.rms_th, self.hf_th

    def _instant_decision(self, rms, hf):
        return int((rms > self.rms_th) and (hf > self.hf_th))

    def update(self, rms, hf):
        now = time.time()

        with self.lock:
            cry_now = self._instant_decision(rms, hf)

            self.window.append(cry_now)
            self.rms_window.append(rms)
            self.hf_window.append(hf)

            smooth_cry = (sum(self.window) / len(self.window)) >= self.vote_th

            if smooth_cry:
                if not self.alert_sent and (now - self.last_alert_time) >= self.min_alert_interval:
                    self.alert_sent = True
                    self.last_alert_time = now

                    avg_rms = sum(self.rms_window) / len(self.rms_window)
                    avg_hf = sum(self.hf_window) / len(self.hf_window)

                    return True, avg_rms, avg_hf
                else:
                    return False, None, None
            else:
                self.alert_sent = False
                return False, None, None
