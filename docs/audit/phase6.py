"""Make a private, randomized listening set. Input recordings stay local."""

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf

from oram.audio.resample import ensure_stereo_float32
from oram.dsp.pitch import pitch_shift
from oram.engines.normalizer import oversampled_peak


def examples(paths):
    rate = 48000
    rng = np.random.default_rng(433)
    t = np.arange(3 * rate) / rate
    white = rng.normal(size=t.shape)
    drone = np.sin(2 * np.pi * t * 220) + np.sin(2 * np.pi * t * 329.6)
    beat = t % 0.375
    for name, x in [
        ("percussion", np.exp(-36 * beat) * (white + np.sin(beat * 410))),
        ("drone", drone),
        ("synthetic rain", white * (0.7 + 0.3 * np.sin(t * 5))),
        ("stereo ambience", np.column_stack((white + drone, np.roll(white, 630) + 0.5 * drone))),
        ("hard loop", np.tile(drone[:20000], 7)),
    ]:
        yield name, ensure_stereo_float32(x / np.abs(x).max() * 0.5, rate, rate)
    for path in paths:
        audio, sr = sf.read(path, dtype="float32")
        yield path.stem, ensure_stereo_float32(audio, sr, rate)


def compare(directory, sources, seed):
    directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    meter = pyloudnorm.Meter(48000)
    with (directory / "key.csv").open("w") as key, (directory / "ratings.csv").open("w") as sheet:
        answer = csv.writer(key)
        score = csv.writer(sheet)
        answer.writerow(["trial", "file", "profile", "seconds_CPU", "LUFS"])
        score.writerow(["trial", "material", "shift", "clicks A/B", "attack A/B", "stereo A/B", "preference"])
        for i, (name, x) in enumerate(examples(sources)):
            for j, shift in enumerate([-12, 7]):
                trial = f"{2*i+j+1:02d}"
                order = ["classic", "linked"]
                rng.shuffle(order)
                pair = []
                for profile in order:
                    os.environ["ORAM_DSP_PROFILE"] = profile
                    start = time.process_time()
                    y = pitch_shift(x, shift, 48000)
                    elapsed = time.process_time() - start
                    db = meter.integrated_loudness(y)
                    if not np.isfinite(db):
                        raise ValueError(f"silent item {name}")
                    pair.append((profile, y * 10 ** ((-20 - db) / 20), elapsed))
                scale = min(1, 0.9 / max(oversampled_peak(y) for _, y, _ in pair))
                for letter, (profile, y, elapsed) in zip("AB", pair, strict=True):
                    y *= scale
                    sf.write(directory / f"{trial}-{letter}.wav", y, 48000, subtype="PCM_24")
                    answer.writerow([trial, letter, profile, round(elapsed, 4), round(meter.integrated_loudness(y), 3)])
                score.writerow([trial, name, shift, "", "", "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("recordings", type=Path, nargs="*")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    compare(args.directory, args.recordings, args.seed)
