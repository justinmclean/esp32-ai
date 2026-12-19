"""Export a backbone and its one-bird experts (train_experts.py) to ESP-DL, for the bird song app.

    <env with esp-ppq>/bin/python research/birds/export_experts.py runs/birds/model17.pt model17_20 runs/birds/split17

Writes to the folder: backbone.espdl (the model up to the average, 176 numbers), and for each
runs/birds/qexpert_NAME_<Bird>.pt an expert <Bird>.espdl with <Bird>.txt (the bird, then "none").
ESP-PPQ sets each activation's range from 256 training windows spread over every bird's data
folder (data/birds and data/birds/new*), the experts from the float backbone's outputs on them.

Then the check, on test-recordist windows from every folder: the 8-bit backbone and experts
(as ESP-PPQ simulates the chip) against float, each window decided as the app does (every expert
runs; the most confident bird at BAR or more wins, else none).
"""
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import train as T  # noqa: E402
from espdl import export_espdl  # noqa: E402
from export import fold  # noqa: E402

FOLDERS = ["data/birds", "data/birds/new", "data/birds/new4", "data/birds/new5", "data/birds/new6"]
BAR = 0.6


def main():
    model, name, dst = sys.argv[1:4]
    root = os.path.join(HERE, "..", "..")
    ck = torch.load(model, map_location="cpu")
    net = T.Net(len(ck["birds"]), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"])
    net.eval()
    backbone = fold(net.body).eval()[:-1]                         # [B, 176, 1, 1]
    T.DEV = "cpu"
    feats = T.Features()

    paths = sorted(glob.glob(os.path.join(T.RUNS, f"qexpert_{name}_*.pt")))
    experts = []
    for p in paths:
        e = torch.load(p, map_location="cpu")
        (wk, w), (bk, b) = sorted(e["state"].items(), key=lambda kv: kv[0].endswith("bias"))
        conv = nn.Conv2d(w.shape[1], w.shape[0], 1)
        conv.weight.data, conv.bias.data = w.float(), b.float()
        experts.append((e["birds"][0], nn.Sequential(conv).eval()))
    print(f"{len(experts)} experts: {', '.join(b for b, _ in experts)}", flush=True)

    rng = np.random.default_rng(0)
    calib, test = [], []
    for d in FOLDERS:
        rows = list(csv.DictReader(open(os.path.join(root, d, "windows.csv"))))
        X = np.load(os.path.join(root, d, "windows.npy"), mmap_mode="r")
        tr = [i for i, r in enumerate(rows) if not T.recordist_test(r["recordist"])]
        te = [i for i, r in enumerate(rows) if T.recordist_test(r["recordist"])]
        with torch.no_grad():
            calib += list(feats(torch.from_numpy(X[sorted(rng.choice(tr, 256 // len(FOLDERS) + 1, replace=False))].astype(np.float32) / 32768)))
            sel = sorted(rng.choice(te, min(200, len(te)), replace=False))
            test.append((feats(torch.from_numpy(X[sel].astype(np.float32) / 32768)), [rows[i]["label"] for i in sel]))
    calib = calib[:256]
    xt = torch.cat([x for x, _ in test])
    labels = sum((l for _, l in test), [])

    os.makedirs(dst, exist_ok=True)
    qb = export_espdl(backbone, os.path.join(dst, "backbone.espdl"), calib, [1, 1, 64, 298])
    with torch.no_grad():
        emb_calib = [backbone(x[None])[0] for x in calib]
        f_emb = backbone(xt)
        q_emb = torch.cat([qb(xt[i:i + 1]) for i in range(len(xt))])
    birds = [b for b, _ in experts]
    f_p, q_p = [], []
    for b, ex in experts:
        fn = b.replace(" ", "_")
        qe = export_espdl(ex, os.path.join(dst, fn + ".espdl"), emb_calib, [1, ex[0].in_channels, 1, 1])
        open(os.path.join(dst, fn + ".txt"), "w").write(f"{b}\nnone\n")
        with torch.no_grad():
            f_p.append(ex(f_emb).flatten(1).softmax(1)[:, 0])
            q_p.append(torch.cat([qe(q_emb[i:i + 1]) for i in range(len(xt))]).flatten(1).softmax(1)[:, 0])

    def decide(ps):
        p = torch.stack(ps, 1)                                    # [N, birds]: each expert's chance of its bird
        c, k = p.max(1)
        return torch.where((c >= BAR) & (c > 0.5), k, torch.full_like(k, -1))   # its bird must also beat its "none"

    fa, qa = decide(f_p), decide(q_p)
    y = torch.tensor([birds.index(l) if l in birds else -1 for l in labels])
    diff = (torch.stack(f_p, 1) - torch.stack(q_p, 1)).abs()
    print(f"\n{len(xt)} test windows from {len(FOLDERS)} folders, decided at bar {BAR}")
    print(f"8-bit agrees with float on {(fa == qa).float().mean():.1%} of windows; "
          f"expert probabilities differ by {diff.mean():.3f} on average, {diff.max():.3f} at most")
    print(f"right: float {(fa == y).float().mean():.1%}, 8-bit {(qa == y).float().mean():.1%}")
    kb = sum(os.path.getsize(os.path.join(dst, b.replace(' ', '_') + '.espdl')) for b in birds) / 1024
    print(f"{dst}: backbone.espdl {os.path.getsize(os.path.join(dst, 'backbone.espdl')) / 1024:.0f} KB, "
          f"{len(birds)} experts {kb:.0f} KB in all")


if __name__ == "__main__":
    main()
