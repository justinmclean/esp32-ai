"""BirdNET 3.0's backbone output (1,280 numbers per 3 s window) for the backbone comparison.

    <birdnet venv>/bin/python -I research/birds/birdnet_embed.py

Writes runs/birds/birdnet_train.npy and birdnet_test.npy, for birdnet_experts.py:
- train: the same windows as train_experts.py's backbone pass, in the same order (the 8 birds'
  and the new birds' training recordists, clean, then each with the same background mixed in);
- test: stream_test.py's streamed windows (a window every 1.5 s of each test recording), in the
  order its cache for the 11 experts holds them (the recording list is read from that cache's
  sidecar runs/birds/stream_files.txt).
Audio is 24 kHz as the board hears it; BirdNET resamples to its own 32 kHz.
"""
import csv
import hashlib
import os
import subprocess
import sys

import birdnet
import numpy as np

ROOT = os.path.expanduser("~/dev/esp32-ai")
DATA = os.path.join(ROOT, "data", "birds")
RUNS = os.path.join(ROOT, "runs", "birds")
SR, WIN, HOP = 24000, 72000, 36000


def recordist_test(name):   # as train.py
    if name.startswith("esc50 fold "):
        return name == "esc50 fold 1"
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0


def windows(d):
    return list(csv.DictReader(open(os.path.join(d, "windows.csv")))), np.load(os.path.join(d, "windows.npy"), mmap_mode="r")


def mixed(X, idx, NX, nidx):
    """expert_test.run's background mixing, the same draws (seed 1, batches of 256)."""
    rng = np.random.default_rng(1)
    for i in range(0, len(idx), 256):
        x = X[np.sort(idx[i:i + 256])].astype(np.float32) / 32768
        n = NX[np.sort(rng.choice(nidx, len(x)))].astype(np.float32) / 32768
        snr = rng.uniform(0, 20, len(x)).astype(np.float32)
        ps, pn = np.maximum((x ** 2).mean(1), 1e-10), np.maximum((n ** 2).mean(1), 1e-10)
        yield from x + n * np.sqrt(ps / pn / 10 ** (snr / 10))[:, None]


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<i2")


def clean(X, idx):
    for i in idx:
        yield X[i].astype(np.float32) / 32768


def encode(m, arrays, what):
    print(what, flush=True)
    r = m.encode_arrays(((a, SR) for a in arrays), n_workers=8)
    return r.embeddings[:, 0, :].astype(np.float32)


def main():
    m = birdnet.load("acoustic", "3.0", "tf", library="litert")
    out_test = os.path.join(RUNS, "birdnet_test.npy")
    if not os.path.exists(out_test):
        ws = []
        for path in open(os.path.join(RUNS, "stream_files.txt")).read().split("\n"):
            if not path:
                continue
            x = decode(path)
            ws += [x[s:s + WIN].astype(np.float32) / 32768 for s in range(0, len(x) - WIN + 1, HOP)]
        np.save(out_test, encode(m, ws, "test"))
    out_train = os.path.join(RUNS, "birdnet_train.npy")
    if not os.path.exists(out_train):
        orows, OX = windows(DATA)
        nrows, NX = windows(sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "new"))
        tr_o = np.nonzero([not recordist_test(r["recordist"]) for r in orows])[0]
        tr_n = np.nonzero([not recordist_test(r["recordist"]) for r in nrows])[0]
        none_o = tr_o[np.array([orows[i]["label"] == "none" for i in tr_o])]
        parts = [encode(m, clean(OX, tr_o), "train, 8 birds, clean"),
                 encode(m, clean(NX, tr_n), "train, new birds, clean"),
                 encode(m, mixed(OX, tr_o, OX, none_o), "train, 8 birds, with background"),
                 encode(m, mixed(NX, tr_n, OX, none_o), "train, new birds, with background")]
        np.save(out_train, np.concatenate(parts))
    print("done", flush=True)


if __name__ == "__main__":
    main()
