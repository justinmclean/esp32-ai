"""Export a trained bird model to ESP-DL (.espdl, 8-bit) and check it against the float model.

    <env with esp-ppq>/bin/python research/birds/export.py runs/birds/model4.pt runs/birds/model4.espdl
    <env with esp-ppq>/bin/python research/birds/export.py runs/birds/model4.pt runs/birds/split --split sydney8

Batch norm is folded into the convolutions first, and the output is left as [1, 9, 1, 1]
(no flatten), so the graph holds only Conv, Relu and GlobalAveragePool. ESP-PPQ sets each
activation's range from 256 training windows. Then the 8-bit model, as ESP-PPQ simulates
the chip, is run on the test windows and its answers compared with the float model's.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import train as T  # noqa: E402
from espdl import export_espdl  # noqa: E402


def fold(seq):
    """A copy of seq with each Conv followed by BatchNorm folded into one Conv."""
    mods, out = list(seq.children()), []
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Sequential):
            out.append(fold(m))
        elif isinstance(m, nn.Conv2d) and i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
            out.append(fuse_conv_bn_eval(m, mods[i + 1]))
            i += 1
        else:
            out.append(m)
        i += 1
    return nn.Sequential(*out)


def main():
    import argparse
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dst", help="the .espdl to write; with --split, a folder")
    ap.add_argument("--data", default=T.DATA, help="the windows the model was trained on")
    ap.add_argument("--split", metavar="EXPERT", help="write backbone.espdl (up to the average, 176 numbers) "
                    "and EXPERT.espdl (those numbers to the answers) separately, so the app can add experts")
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu")
    birds = ck["birds"]
    net = T.Net(len(birds), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"])
    net.eval()
    body = fold(net.body).eval()                                   # output [B, 9, 1, 1]
    T.DEV = "cpu"
    feats = T.Features()

    rows = list(csv.DictReader(open(os.path.join(a.data, "windows.csv"))))
    X = np.load(os.path.join(a.data, "windows.npy"), mmap_mode="r")
    tr = [i for i, r in enumerate(rows) if not T.recordist_test(r["recordist"])]
    te = [i for i, r in enumerate(rows) if T.recordist_test(r["recordist"])]
    rng = np.random.default_rng(0)

    def spec(idx):
        return feats(torch.from_numpy(X[sorted(idx)].astype(np.float32) / 32768))

    with torch.no_grad():
        calib = list(spec(rng.choice(tr, 256, replace=False)))
        tsel = sorted(rng.choice(te, 600, replace=False))
        xt = spec(tsel)
        f_net = net(xt).argmax(1)
        f_body = body(xt).flatten(1).argmax(1)
    print(f"folding batch norm changes {int((f_net != f_body).sum())} of {len(tsel)} answers", flush=True)
    y = torch.tensor([birds.index(rows[i]["label"]) for i in tsel])

    if not a.split:
        q = export_espdl(body, a.dst, calib, [1, 1, 64, 298])
        with torch.no_grad():
            q_out = torch.cat([q(xt[i:i + 1]).flatten(1) for i in range(len(xt))]).argmax(1)
        print(f"8-bit agrees with float on {(q_out == f_body).float().mean():.1%} of {len(tsel)} test windows")
        print(f"accuracy: float {(f_body == y).float().mean():.1%}, 8-bit {(q_out == y).float().mean():.1%}")
        print(f"{a.dst}: {os.path.getsize(a.dst) / 1024:.0f} KB")
        return

    os.makedirs(a.dst, exist_ok=True)
    backbone, head = body[:-1], body[-1:]                         # [B, 176, 1, 1], then the last 1x1 conv
    c = head[0].in_channels
    bpath, hpath = os.path.join(a.dst, "backbone.espdl"), os.path.join(a.dst, f"{a.split}.espdl")
    qb = export_espdl(backbone, bpath, calib, [1, 1, 64, 298])
    with torch.no_grad():
        emb_calib = [backbone(x[None])[0] for x in calib]         # the expert is set up on float backbone outputs
    qh = export_espdl(head, hpath, emb_calib, [1, c, 1, 1])
    with open(hpath[:-6] + ".txt", "w") as f:                     # the expert's answers, "none" last
        f.write("\n".join(birds) + "\n")
    with torch.no_grad():   # as on the board: 8-bit backbone, its output to float, then the 8-bit expert
        q_out = torch.cat([qh(qb(xt[i:i + 1])).flatten(1) for i in range(len(xt))]).argmax(1)
    print(f"8-bit backbone + expert agree with float on {(q_out == f_body).float().mean():.1%} of {len(tsel)} test windows")
    print(f"accuracy: float {(f_body == y).float().mean():.1%}, 8-bit split {(q_out == y).float().mean():.1%}")
    print(f"{bpath}: {os.path.getsize(bpath) / 1024:.0f} KB, {hpath}: {os.path.getsize(hpath) / 1024:.1f} KB, {c} numbers between them")


if __name__ == "__main__":
    main()
