import argparse
import numpy as np
import soundfile as sf

from baby_monitor.mic_array import get_mic_positions
from baby_monitor.doa import estimate_doa_srp
from baby_monitor.beamformer import STFTDelayAndSumStreaming
from baby_monitor.filtering import highpass
from baby_monitor.features import extract_features
from baby_monitor.detector import CryDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wavfile", help="Path to a multichannel WAV file")
    parser.add_argument("--frame", type=int, default=1024)
    parser.add_argument("--hop", type=int, default=1024)
    args = parser.parse_args()

    audio, fs = sf.read(args.wavfile)   # shape (samples, channels)
    print(f"Loaded {args.wavfile} with shape {audio.shape} at {fs} Hz")

    if len(audio.shape) < 2:
        nchannels = 1
    else:
        nchannels = audio.shape[1]


    mic_positions = get_mic_positions()

    if nchannels > 1:
        # --- DOA on first 2 seconds ---
        snippet = audio[:2*fs, :]
        doa = estimate_doa_srp(snippet, fs, mic_positions)
        print(f"Estimated DOA: {doa:.1f}°")
    else:
        doa = 0

    bf = STFTDelayAndSumStreaming(
        mic_positions=mic_positions,
        fs=16000,
        doa_deg=doa,
        nfft=1024,
        hop=args.hop
    )

    # Abrir archivo para escritura (16 kHz, 1 canal)
    out_path = "beamformed_output.wav"
    fs = 16000

    detector = CryDetector()
    print("Processing...")

    # Loop through frames

    decisions = []
    n = len(audio)
    idx = 0
    with sf.SoundFile(out_path, mode='w', samplerate=fs, channels=1) as f:
        while idx + args.hop <= n:
            chunk = audio[idx : idx + args.hop]

            # Beamform
            # mono = delay_and_sum(chunk, fs, mic_positions, doa)
            if nchannels == 1:
                mono = chunk.copy()
            else:
                if chunk.shape[0] < args.hop:
                    # zero-pad last chunk
                    pad = np.zeros((args.hop - chunk.shape[0], chunk.shape[1]))
                    chunk = np.vstack([chunk, pad])
                mono = bf.process_chunk(chunk)  # length hop
            # optional clipping / normalization
            y = np.clip(mono, -1.0, 1.0)
            f.write(y.astype(np.float32))
            # Filter
            mono = highpass(mono, fs)



            # Features
            rms, hf = extract_features(mono, fs)

            # Detection
            if detector.update(rms, hf):
                print(f"[{idx/fs:.2f}s] 🔥 Cry detected!")
                decisions.append(1)
            else:
                print(f"[{idx/fs:.2f}s] rms={rms:.3f} hf={hf:.3e}")
                decisions.append(0)

            idx += args.hop

    cur_state = decisions[0]

    label_map = {
        0: "no_cry",
        1: "cry"
    }

    out_path = "cry_labels1.txt"

    with open(out_path, "w") as f:
        cur_state = decisions[0]
        ini_section = 0
        end_section = 0

        for i in range(1, len(decisions)):
            if decisions[i] == cur_state:
                end_section = i
            else:
                # close previous segment
                start_t = ini_section * args.hop / fs
                end_t = end_section * args.hop / fs
                label = label_map.get(cur_state, str(cur_state))

                line = f"{start_t:.6f}\t{end_t:.6f}\t{label}\n"
                f.write(line)
                print(line.strip())

                # start new segment
                cur_state = decisions[i]
                ini_section = i
                end_section = i

            # handle final segment
            if i == len(decisions) - 1:
                start_t = ini_section * args.hop / fs
                end_t = end_section * args.hop / fs
                label = label_map.get(cur_state, str(cur_state))

                line = f"{start_t:.6f}\t{end_t:.6f}\t{label}\n"
                f.write(line)
                print(line.strip())


if __name__ == "__main__":
    main()
