import time
from collections import deque

class CryDetector:
    """
    Cry detector with smoothing and alert de-duplication.
    Sends only ONE alert per crying episode.
    """

    def __init__(
        self,
        rms_th=0.02,
        hf_th=1e-4,
        window_size=10,
        vote_th=0.6,
        min_alert_interval=60.0  # seconds
    ):
        self.rms_th = rms_th
        self.hf_th = hf_th

        self.window = deque(maxlen=window_size)
        self.vote_th = vote_th

        self.min_alert_interval = min_alert_interval

        self.alert_sent = False
        self.last_alert_time = 0.0

    def _instant_decision(self, rms, hf):
        return int((rms > self.rms_th) and (hf > self.hf_th))

    def update(self, rms, hf):
        now = time.time()

        # 1️⃣ Instantaneous decision
        cry_now = self._instant_decision(rms, hf)
        self.window.append(cry_now)

        # 2️⃣ Smoothed decision
        smooth_cry = (
            sum(self.window) / len(self.window)
        ) >= self.vote_th

        # 3️⃣ Alert logic
        if smooth_cry:
            if not self.alert_sent and (now - self.last_alert_time) >= self.min_alert_interval:
                self.alert_sent = True
                self.last_alert_time = now
                return True  # 🔔 SEND ALERT
            else:
                return False
        else:
            # Cry has stopped → re-arm system
            self.alert_sent = False
            return False
