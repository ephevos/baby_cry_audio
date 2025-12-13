import numpy as np

class STFTDelayAndSumStreaming:
    def __init__(self, mic_positions, fs, doa_deg, nfft=1024, hop=None, c=343.0):
        """
        mic_positions: (2, M)
        fs: sample rate
        doa_deg: steering azimuth (degrees)
        nfft: STFT window length
        hop: hop size (default nfft//2)
        """
        self.mic_positions = np.asarray(mic_positions)
        self.fs = fs
        self.c = c
        self.nfft = int(nfft)
        self.hop = int(hop if hop is not None else nfft // 2)
        self.win = np.hanning(self.nfft)
        self.M = self.mic_positions.shape[1]

        # delays in seconds (relative)
        self.delays = self._compute_delays(doa_deg)
        # freqs for rfft
        self.freqs = np.fft.rfftfreq(self.nfft, 1.0 / fs)
        # precompute phase shifts (M x F)
        # shape (M, F)
        self.phase_shifts = np.exp(-1j * 2.0 * np.pi * np.outer(self.delays, self.freqs))

        # internal circular buffer for each mic to build frames (nfft samples)
        # store newest samples to the right
        self.input_buf = np.zeros((self.M, self.nfft))
        # overlap-add output buffer (holds future samples), length nfft
        self.ola_buf = np.zeros(self.nfft)
        # position in frames: we process whenever we have hop new samples
        # nothing else needed; each process_chunk call provides exactly hop samples

    def _compute_delays(self, doa_deg):
        doa_rad = np.deg2rad(doa_deg)
        direction = np.array([np.cos(doa_rad), np.sin(doa_rad)])  # 2D
        proj = np.dot(direction, self.mic_positions)  # shape (M,)
        delays = proj / self.c
        delays -= delays.min()  # relative delays, first arriving = 0
        return delays  # seconds

    def process_chunk(self, chunk):
        """
        chunk: ndarray (hop, M)  (rows=time, cols=mics)
        returns: ndarray (hop,) beamformed audio
        """
        chunk = np.asarray(chunk)
        assert chunk.shape[1] == self.M, "chunk must be shape (hop, M)"
        assert chunk.shape[0] == self.hop, "chunk length must equal hop"

        # 1) push new samples into circular input buffer (shift left and append)
        self.input_buf = np.roll(self.input_buf, -self.hop, axis=1)
        # place new chunk at the end (rightmost hop positions)
        self.input_buf[:, -self.hop :] = chunk.T

        # 2) build windowed frame per mic (frame is the whole nfft window)
        frames = self.input_buf * self.win[np.newaxis, :]  # shape (M, nfft)

        # 3) FFT per mic (rfft)
        X = np.fft.rfft(frames, axis=1)   # (M, F)

        # 4) apply steering (phase shifts) and sum across mics
        Y = np.sum(X * self.phase_shifts, axis=0) / float(self.M)  # (F,)

        # 5) IFFT back to time domain
        y_frame = np.fft.irfft(Y, n=self.nfft)  # length nfft, real

        # 6) apply synthesis window (we already applied analysis window -> use same)
        # Convention: use same window both analysis and synthesis; normalization handled by overlap-add
        y_frame *= self.win

        # 7) overlap-add: add y_frame into ola_buf, read out the first hop samples
        out = self.ola_buf[: self.hop] + y_frame[: self.hop]

        # shift ola_buf left by hop and append the tail of y_frame
        self.ola_buf[: -self.hop] = self.ola_buf[self.hop :]
        self.ola_buf[-self.hop :] = 0.0
        self.ola_buf += y_frame  # now ola_buf contains the future overlap

        # 8) out is length hop
        return out

    def flush(self):
        """
        Call at the end of stream to drain remaining buffered samples.
        Returns list of remaining hop-sized blocks (last block may be shorter).
        """
        outputs = []
        # keep processing with zeros until ola_buf is essentially empty
        # we need to feed zeros as input chunks until remaining energy in ola_buf small
        zero_chunk = np.zeros((self.hop, self.M))
        # We will process until ola_buf is nearly zero (or up to nfft//hop iterations)
        max_iter = int(np.ceil(self.nfft / float(self.hop))) + 2
        for _ in range(max_iter):
            out = self.process_chunk(zero_chunk)
            outputs.append(out)
            if np.allclose(self.ola_buf, 0.0, atol=1e-8):
                break
        return outputs
