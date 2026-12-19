"""Score several trained models on the same test windows (train.py's held-out recordists).

    .venv/bin/python research/birds/compare.py runs/birds/model.pt runs/birds/model2.pt [--data data/birds]

Per answer: recall (share of its windows named correctly) and precision (share of the
model's answers for it that are right). "False alarms" is the share of "none" windows
named as a bird, the error that would put wrong lines in the log.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402


def load(path):
    ck = torch.load(path, map_location="cpu")
    birds = ck.get("birds", T.BIRDS) if isinstance(ck, dict) else T.BIRDS
    net = T.Net(len(birds), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"] if "state" in ck else ck)
    return net.eval().to(T.DEV), birds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default=T.DATA)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.data, "windows.csv"))))
    X = np.load(os.path.join(a.data, "windows.npy"), mmap_mode="r")
    te = [i for i, r in enumerate(rows) if T.recordist_test(r["recordist"])]
    feats = T.Features().to(T.DEV)
    results = {}
    for m in a.models:
        net, birds = load(m)
        y = torch.tensor([birds.index(rows[i]["label"]) for i in te])
        preds = []
        with torch.no_grad():
            for k in range(0, len(te), 512):
                xb = torch.from_numpy(X[te[k:k + 512]].astype(np.float32) / 32768).to(T.DEV)
                preds.append(net(feats(xb)).argmax(1).cpu())
        p = torch.cat(preds)
        results[os.path.basename(m)] = (birds, y, p)
    names = list(results)
    birds = results[names[0]][0]
    print(f"{len(te)} test windows\n")
    print(f"{'':26s}" + "".join(f"{n:>22s}" for n in names))
    print(f"{'overall accuracy':26s}" + "".join(f"{(p == y).float().mean():22.1%}" for _, y, p in results.values()))
    none = birds.index("none")
    print(f"{'false alarms (none->bird)':26s}" + "".join(
        f"{((y == none) & (p != none)).sum() / (y == none).sum():22.1%}" for _, y, p in results.values()))
    print(f"\n{'recall / precision':26s}" + "".join(f"{n:>22s}" for n in names))
    for i, b in enumerate(birds):
        cells = []
        for _, y, p in results.values():
            rec = ((y == i) & (p == i)).sum() / max((y == i).sum(), 1)
            pre = ((y == i) & (p == i)).sum() / max((p == i).sum(), 1)
            cells.append(f"{rec:7.1%} / {pre:6.1%}")
        print(f"{b:26s}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
