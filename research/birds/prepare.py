"""Cut training windows from the xeno-canto recordings, using BirdNET's scores.

    python -I research/birds/prepare.py scores1.csv [scores2.csv ...] [--credits data/birds/xc/credits.csv] [--out data/birds]

Each scores file comes from pick.py (BirdNET 3.0, limited to the 8 birds, 3 s windows every
1.5 s), with its .files.txt listing the files it scored. Only those files are used: a file
BirdNET never scored would otherwise look like all "none".
A window is the file's own bird if BirdNET gives that bird at least 0.5 and no other of the 8
reaches 0.5. A window is "none of these" if BirdNET gives none of the 8 even 0.05. At most
--max-pos of the bird (default 40) and 20 "none" per file, spread through the file, so long recordings don't dominate.

With --esc50, also adds ESC-50's everyday sounds (knocks, footsteps, wind, voices...) as
"none": every clip except chirping birds whose BirdNET scores (esc50.csv from pick.py) give
none of the 8 even 0.05 anywhere, two 3 s windows per 5 s clip. ESC-50 is CC BY-NC 3.0, with
each clip's credit in its LICENSE file. Its recordist field is "esc50 fold N", and train.py
tests on fold 1.

Writes windows.npy (int16, 3 s at 24 kHz each) and windows.csv in --out.
Decoding is ffmpeg's; nothing is resampled here.
"""
import argparse
import csv
import os
import subprocess
from collections import defaultdict

import numpy as np

SR, WIN, HOP = 24000, 3.0, 1.5
ROOT = os.path.expanduser("~/dev/esp32-ai/data/birds")
MAX_NEG = 20


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<i2")


def spread(xs, k):
    if len(xs) <= k:
        return xs
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--xc", default=os.path.join(ROOT, "xc"), help="the recordings' folder")
    ap.add_argument("--credits", help="default: credits.csv in --xc")
    ap.add_argument("--out", default=ROOT)
    ap.add_argument("--max-pos", type=int, default=40, help="most windows of the bird per recording")
    ap.add_argument("--esc50", nargs=2, metavar=("ESC50_DIR", "SCORES"), help="ESC-50 folder and its pick.py scores")
    a = ap.parse_args()
    xc = os.path.abspath(a.xc)
    a.credits = a.credits or os.path.join(xc, "credits.csv")
    scored = set()
    scores = defaultdict(lambda: defaultdict(dict))         # file -> start -> species -> conf
    for sf in a.scores:
        scored |= {os.path.relpath(f, xc) for f in open(sf.rsplit(".", 1)[0] + ".files.txt").read().splitlines() if f}
        for r in csv.DictReader(open(sf)):
            rel = os.path.relpath(r["input"], xc)
            scores[rel][float(r["start_time"])][r["species_name"].split("_")[0]] = float(r["confidence"])
    credits = {r["file"]: r for r in csv.DictReader(open(a.credits)) if r["file"] in scored}
    print(f"{len(credits)} scored files with credits", flush=True)
    out, rows = [], []
    for n, (rel, c) in enumerate(credits.items()):
        x = decode(os.path.join(xc, rel))
        starts = [i * HOP for i in range(int((len(x) / SR - WIN) / HOP) + 1)]
        s = scores.get(rel, {})
        pos = [t for t in starts if s.get(t, {}).get(c["species"], 0) >= 0.5
               and all(v < 0.5 for k, v in s.get(t, {}).items() if k != c["species"])]
        neg = [t for t in starts if not s.get(t)]
        for label, ts in ((c["bird"], spread(pos, a.max_pos)), ("none", spread(neg, MAX_NEG))):
            for t in ts:
                i0 = int(t * SR)
                w = x[i0:i0 + int(WIN * SR)]
                if len(w) != int(WIN * SR):
                    print(f"  short window: {rel} at {t} s, {len(w)} samples, file {len(x)} samples", flush=True)
                    continue
                out.append(w)
                rows.append(dict(label=label, file=rel, start=t, recordist=c["recordist"], id=c["id"]))
        if n % 50 == 0:
            print(f"{n}/{len(credits)} files, {len(rows)} windows", flush=True)
    if a.esc50:
        root, sf = os.path.abspath(a.esc50[0]), os.path.abspath(a.esc50[1])
        done = set(open(sf.rsplit(".", 1)[0] + ".files.txt").read().split())
        heard = {r["input"] for r in csv.DictReader(open(sf))}         # clips where BirdNET heard one of the 8
        kept = dropped = 0
        for r in csv.DictReader(open(os.path.join(root, "meta", "esc50.csv"))):
            path = os.path.join(root, "audio", r["filename"])
            if r["category"] == "chirping_birds" or path not in done:
                continue
            if path in heard:
                dropped += 1
                continue
            x = decode(path)
            for t in (0.0, 2.0):
                i0 = int(t * SR)
                if len(x) >= i0 + int(WIN * SR):
                    out.append(x[i0:i0 + int(WIN * SR)])
                    rows.append(dict(label="none", file="esc50/" + r["filename"], start=t,
                                     recordist=f"esc50 fold {r['fold']}", id=r["filename"]))
            kept += 1
        print(f"ESC-50: {kept} clips kept, {dropped} dropped because BirdNET heard one of the 8", flush=True)
    np.save(os.path.join(a.out, "windows.npy"), np.stack(out))
    with open(os.path.join(a.out, "windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[r["label"]] += 1
    for k, v in sorted(counts.items()):
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
