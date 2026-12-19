"""Train one expert per bird on model4's fixed backbone, quickly and all the same way.

    .venv/bin/python research/birds/train_experts.py runs/birds/model4.pt data/birds/new[,data/birds/new4] [NAME]

The backbone runs once over the training recordists' windows (the 8 birds' and the new birds'),
each clean and once with background mixed in, and its outputs (176 numbers per window) are saved
in runs/birds/backbone_out.pt. Each expert is then one layer on those numbers, trained in seconds:
its bird against everything else ("none": other birds and background), the bird 7.5% of training,
its share in model4's (train.py gives the 8 birds 60% between them). Saved as runs/birds/qexpert_<bird>.pt in train.py's checkpoint form (the last layer
only; the standardising is folded into it), for stream_test.py --expert.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import expert_test as E  # noqa: E402
import train as T  # noqa: E402


BIRD_SHARE = (1 - E.NONE_SHARE) / 8   # a bird's share of model4's training: 60% shared by 8 birds, 7.5% each


def main():
    full, birds9 = E.load(sys.argv[1])
    name = sys.argv[3] if len(sys.argv) > 3 else ""             # keeps another run's outputs and experts apart
    cache = os.path.join(T.RUNS, f"backbone_out{'_' + name if name else ''}.pt")
    if os.path.exists(cache):
        c = torch.load(cache)
        e, lab = c["e"], c["lab"]
    else:
        orows, OX = E.windows(T.DATA)
        sets = [(orows, OX)] + [E.windows(d) for d in sys.argv[2].split(",")]   # the 8 birds', then each new folder's
        trs = [np.nonzero([not T.recordist_test(r["recordist"]) for r in rows])[0] for rows, _ in sets]
        none_o = trs[0][np.array([orows[i]["label"] == "none" for i in trs[0]])]
        feats = T.Features().to(T.DEV)
        parts = [E.run(full, X, tr, feats)[0] for (_, X), tr in zip(sets, trs)]
        parts += [E.run(full, X, tr, feats, noise=(OX, none_o))[0] for (_, X), tr in zip(sets, trs)]
        e = torch.cat(parts)
        lab = [rows[i]["label"] for (rows, _), tr in zip(sets, trs) for i in tr] * 2
        torch.save(dict(e=e, lab=lab), cache)
    birds = sorted(set(lab) - {"none"})
    print(f"{len(lab)} backbone outputs ({len(lab) // 2} windows, clean and with background); {len(birds)} birds", flush=True)

    last = len(full.body) - 1
    mu, sd = e.mean(0), e.std(0) + 1e-6
    for b in birds:
        y = torch.tensor([0 if l == b else 1 for l in lab])     # 0: the bird, 1: none
        lin = E.train_expert_layer(e, y, 2, none_share=1 - BIRD_SHARE)
        w = lin.weight.detach() / sd                             # fold the standardising into the layer
        bias = lin.bias.detach() - (lin.weight.detach() * (mu / sd)).sum(1)
        state = {f"body.{last}.weight": w[:, :, None, None], f"body.{last}.bias": bias}
        path = os.path.join(T.RUNS, f"qexpert{'_' + name if name else ''}_{b.replace(' ', '_')}.pt")
        torch.save(dict(state=state, birds=[b, "none"], backbone=sys.argv[1]), path)
        print(f"  {b:26s} {int((y == 0).sum()):5d} windows of it -> {os.path.basename(path)}", flush=True)


if __name__ == "__main__":
    main()
