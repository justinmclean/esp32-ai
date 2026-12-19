"""Play held-out bird calls from the Mac's speaker, record them on the board, and run the model.

    .venv/bin/python research/birds/speaker_test.py [--port /dev/cu.usbmodem101] [--per-bird 2]

Needs firmware/benchmarks/mic on the board, sitting near the Mac's speaker. Clips are 3 s
windows from test recordists only (the ones train.py holds out), 2 s of silence between.
The recording is lined up with what was played by cross-correlation, then each clip's
3 s is given to the model. Saves runs/birds/speaker_test.wav for BirdNET or listening.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
import serial
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402

SR, CLIP, GAP = T.SR, 3 * T.SR, 2 * T.SR


def record(port, ms):
    p = serial.Serial(port, 115200, timeout=0.2)
    time.sleep(0.5)
    p.read(1 << 16)
    p.write(f"rec {SR} {ms} 1 4\n".encode())
    return p


def collect(p, ms):
    buf, t0 = b"", time.time()
    while True:
        buf += p.read(4096)
        if b"PCM " in buf:
            tail = buf.split(b"PCM ", 1)[1]
            if b"\n" in tail and tail.split(b"\n", 1)[0].isdigit():
                break
        if time.time() - t0 > ms / 1000 + 15:
            sys.exit(f"no reply from the board: {buf[-300:]!r}")
    head, rest = buf.split(b"PCM ", 1)[1].split(b"\n", 1)
    n = int(head)
    while len(rest) < n:
        rest += p.read(n - len(rest))
    return np.frombuffer(rest[:n], "<i2").astype(np.float32) / 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem101")
    ap.add_argument("--per-bird", type=int, default=2)
    ap.add_argument("--model", default=os.path.join(T.RUNS, "model.pt"))
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu")
    birds = ck["birds"] if isinstance(ck, dict) and "birds" in ck else T.BIRDS
    net = T.Net(len(birds), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"] if "state" in ck else ck)
    net.eval()
    feats = T.Features()

    rows = list(csv.DictReader(open(os.path.join(T.DATA, "windows.csv"))))
    X = np.load(os.path.join(T.DATA, "windows.npy"), mmap_mode="r")
    rng = np.random.default_rng(1)
    picks = []
    for b in birds[:-1]:
        idx = [i for i, r in enumerate(rows) if r["label"] == b and T.recordist_test(r["recordist"])]
        picks += [(b, i) for i in rng.choice(idx, a.per_bird, replace=False)]
    rng.shuffle(picks)

    play = np.zeros(SR + len(picks) * (CLIP + GAP), np.float32)            # 1 s lead-in
    starts = []
    for k, (b, i) in enumerate(picks):
        s = SR + k * (CLIP + GAP)
        clip = X[i].astype(np.float32) / 32768
        play[s:s + CLIP] = clip / max(np.abs(clip).max(), 1e-6) * 0.9     # each clip to the same peak
        starts.append(s)
    path = os.path.join(tempfile.mkdtemp(), "play.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((play * 32767).astype("<i2").tobytes())

    ms = int(len(play) / SR * 1000) + 3000
    print(f"{len(picks)} clips, {len(play) / SR:.0f} s; recording {ms / 1000:.0f} s", flush=True)
    p = record(a.port, ms)
    time.sleep(0.5)
    subprocess.run(["afplay", path], check=True)
    rec = collect(p, ms)

    # Line the recording up with what was played.
    n = 1 << int(np.ceil(np.log2(len(rec) + len(play))))
    cc = np.fft.irfft(np.fft.rfft(rec, n) * np.conj(np.fft.rfft(play, n)), n)
    lag = int(np.argmax(cc[:len(rec)]))
    print(f"recording lags playback by {lag / SR:.2f} s", flush=True)
    os.makedirs(T.RUNS, exist_ok=True)
    out = os.path.join(T.RUNS, "speaker_test.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(rec, -1, 1) * 32767).astype("<i2").tobytes())

    xs = torch.stack([torch.from_numpy(rec[lag + s:lag + s + CLIP].copy()) for s in starts])
    with torch.no_grad():
        pr = F.softmax(net(feats(xs)), 1)
    right = 0
    with open(os.path.join(T.RUNS, "speaker_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "played", "answer", "confidence", "played_confidence"])
        for (b, i), s, q in zip(picks, starts, pr):
            k = int(q.argmax())
            ok = birds[k] == b
            right += ok
            w.writerow([f"{(lag + s) / SR:.2f}", b, birds[k], f"{q[k]:.2f}", f"{q[birds.index(b)]:.2f}"])
            print(f"  {(lag + s) / SR:5.1f} s  played {b:26s} -> {birds[k]:26s} {q[k]:.2f} {'ok' if ok else ''}")
    print(f"{right}/{len(picks)} right; recording saved to {out}")


if __name__ == "__main__":
    main()
