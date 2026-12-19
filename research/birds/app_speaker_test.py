"""Play held-out bird calls from the Mac's speaker to the bird song app running on the board.

    .venv/bin/python research/birds/app_speaker_test.py [--port /dev/cu.usbmodem101] [--per-bird 2]

Needs firmware/esp32_birdsong on the board, near the Mac's speaker. Clips are 3 s windows
from test recordists only (the ones train.py holds out), each scaled to the same peak, with
GAP s of silence between. The board's "W" lines (one per 1.5 s window) and "LOG" lines (calls
and bouts written to the SD card) are timed on the Mac as they arrive.

With --length over 3, each clip is that many seconds of the source recording, centred on
the 3 s window (more like a bird calling for a while). A clip counts as found if a window
that overlaps it by 2 s or more names the played bird at 0.5 or more. Also reports windows that named a bird while nothing, or another bird, played.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave

import numpy as np
import serial

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402

SR, CLIP = T.SR, 3 * T.SR
SHORT = ["Kookaburra", "Magpie", "Noisy Miner", "Galah", "Cockatoo", "Currawong", "Whipbird", "Magpie-lark", "none"]
LAG = 0.25   # s from a window's end to its line arriving: spectrogram, model, serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem101")
    ap.add_argument("--per-bird", type=int, default=2)
    ap.add_argument("--gap", type=float, default=3.0)
    ap.add_argument("--length", type=float, default=3.0, help="seconds per clip, from the source recording")
    ap.add_argument("--data", default=T.DATA)
    a = ap.parse_args()
    gap, L = int(a.gap * SR), a.length
    n = int(L * SR)

    rows = list(csv.DictReader(open(os.path.join(a.data, "windows.csv"))))
    X = np.load(os.path.join(a.data, "windows.npy"), mmap_mode="r")
    rng = np.random.default_rng(1)
    picks = []
    for b in T.BIRDS[:-1]:
        idx = [i for i, r in enumerate(rows) if r["label"] == b and T.recordist_test(r["recordist"])]
        picks += [(b, i) for i in rng.choice(idx, a.per_bird, replace=False)]
    rng.shuffle(picks)

    lead = 2 * SR
    play = np.zeros(lead + len(picks) * (n + gap), np.float32)
    starts = []
    for k, (b, i) in enumerate(picks):
        s = lead + k * (n + gap)
        if L <= 3:
            clip = X[i].astype(np.float32) / 32768
        else:   # decode L s around the window from the source recording
            r = rows[i]
            ss = max(0.0, float(r["start"]) - (L - 3) / 2)
            raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", str(ss), "-t", str(L), "-i",
                                  os.path.join(a.data, "xc", r["file"]), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                                 capture_output=True, check=True).stdout
            clip = np.frombuffer(raw, "<i2")[:n].astype(np.float32) / 32768
        play[s:s + len(clip)] = clip / max(np.abs(clip).max(), 1e-6) * 0.9
        starts.append(s / SR)
    path = os.path.join(tempfile.mkdtemp(), "play.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((play * 32767).astype("<i2").tobytes())

    p = serial.Serial()
    p.port, p.baudrate, p.timeout = a.port, 115200, 0.1
    p.dtr = p.rts = False
    p.open()
    p.write(f"t {int(time.time() + time.localtime().tm_gmtoff)}\n".encode())
    lines, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            ln = p.readline()
            if ln:
                lines.append((time.time(), ln.decode(errors="replace").strip()))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    print(f"{len(picks)} clips, {len(play) / SR:.0f} s", flush=True)
    t0 = time.time()
    subprocess.run(["afplay", path], check=True)
    time.sleep(36)   # let calls end and the 30 s bout gap pass, so bouts are written
    stop.set()
    th.join()

    wins = []   # (start s, end s, answer, confidence), relative to playback start
    for t, ln in lines:
        if ln.startswith("W "):
            f = ln.split()
            end = t - LAG - t0   # "W <s> <answer, may be two words> <conf> feat <ms> ms net <ms> ms"
            wins.append((end - 3, end, " ".join(f[2:-7]), float(f[-7])))
    found = 0
    print("\nclip start  played          windows (answer conf), overlap >= 2 s")
    for (b, _), s in zip(picks, starts):
        short = SHORT[T.BIRDS.index(b)]
        ov = [w for w in wins if min(w[1], s + L) - max(w[0], s) >= 2]
        hits = [w for w in ov if w[2] == short and w[3] >= 0.5]
        found += bool(hits)
        if L <= 3:
            print(f"  {s:6.1f} s  {short:14s}  " + ", ".join(f"{w[2]} {w[3]:.2f}" for w in ov) + ("   found" if hits else ""))
        else:
            print(f"  {s:6.1f} s  {short:14s}  {len(hits)}/{len(ov)} windows   " + " ".join(f"{w[2][:5]}:{w[3]:.2f}" for w in ov))
    print(f"\n{found}/{len(picks)} clips found")

    named = [w for w in wins if w[2] != "none" and w[3] >= 0.5]
    wrong = []
    for w in named:
        played = {SHORT[T.BIRDS.index(b)] for (b, _), s in zip(picks, starts) if min(w[1], s + L) - max(w[0], s) > 0}
        if w[2] not in played:
            wrong.append((w, played))
    print(f"{len(named)} windows named a bird; {len(wrong)} named one that was not playing:")
    for w, pl in wrong:
        print(f"  {w[0]:6.1f} s  {w[2]} {w[3]:.2f}   playing: {', '.join(pl) or 'nothing'}")
    # Calls the app logged: which clip each falls in, by its start and length on the board's clock.
    import calendar
    off = time.localtime(t0).tm_gmtoff
    good = bad = 0
    found_calls = set()
    print("\ncalls logged (start relative to playback, bird, seconds, confidence):")
    for t, ln in lines:
        if ln.startswith("LOG /calls.csv"):
            stamp, bird, secs, conf = ln.split(" ", 2)[2].split(",")
            st = calendar.timegm(time.strptime(stamp, "%Y-%m-%d %H:%M:%S")) - off - t0
            en = st + float(secs)
            played = [(k, SHORT[T.BIRDS.index(b)]) for k, ((b, _), s) in enumerate(zip(picks, starts)) if min(en, s + L) - max(st, s) > 0]
            ok = any(n == bird for _, n in played)
            good += ok
            bad += not ok
            found_calls |= {k for k, n in played if n == bird}
            print(f"  {st:6.1f} s  {bird:12s} {secs:>5s} s  {conf}   playing: {', '.join(n for _, n in played) or 'nothing'}{'' if ok else '   WRONG'}")
    print(f"{good + bad} calls logged: {good} right, {bad} wrong; {len(found_calls)}/{len(picks)} clips have a right call")
    print("\nSD log lines:")
    for t, ln in lines:
        if ln.startswith("LOG"):
            print(f"  {ln}")


if __name__ == "__main__":
    main()
