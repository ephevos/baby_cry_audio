class CryDetector:
    """
    Simple crying detector with two thresholds + hangover.
    """

    def __init__(self, rms_th=0.02, hf_th=1e-4, hangover=10):
        self.rms_th = rms_th
        self.hf_th = hf_th
        self.hangover = hangover
        self.counter = 0
        self.alert = False

    def update(self, rms, hf):
        crying_now = (rms > self.rms_th) and (hf > self.hf_th)

        if crying_now:
            self.counter = self.hangover
            self.alert = True
        else:
            if self.counter > 0:
                self.counter -= 1
            else:
                self.alert = False

        return self.alert

