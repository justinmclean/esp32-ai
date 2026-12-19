"""Experts on BirdNET's backbone against experts on model4's: does a backbone that heard many birds help?

    .venv/bin/python research/birds/birdnet_experts.py

Uses birdnet_embed.py's output (BirdNET 3.0, 1,280 numbers per window, trained on thousands of
species) and trains the same 11 single-bird experts as train_experts.py, the same way (one
layer, the bird 7.5% of training, on the same windows). Scored exactly as stream_test.py, on its
streamed test windows (from its cache for the model4 experts, which also holds the truth), and
printed next to the model4-backbone experts.
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import expert_test as E  # noqa: E402
import stream_test as ST  # noqa: E402
import train as T  # noqa: E402
import train_experts as TE  # noqa: E402

ORDER = ["Laughing Kookaburra", "Australian Magpie", "Noisy Miner", "Galah", "Sulphur-crested Cockatoo", "Pied Currawong",
         "Eastern Whipbird", "Magpie-lark", "Australian Raven", "Pacific Koel", "Red Wattlebird"]   # stream_test's ids


def main():
    lab = torch.load(os.path.join(T.RUNS, "backbone_out.pt"))["lab"]
    e = torch.from_numpy(np.load(os.path.join(T.RUNS, "birdnet_train.npy")))
    et = torch.from_numpy(np.load(os.path.join(T.RUNS, "birdnet_test.npy")))
    c = torch.load(sorted(glob.glob(os.path.join(T.RUNS, "stream_cache_11experts_*.pt")))[-1])
    Y, F_id, S = c["Y"], c["F_id"], c["S"]
    assert len(e) == len(lab) and len(et) == len(Y), (len(e), len(lab), len(et), len(Y))
    mu, sd = e.mean(0), e.std(0) + 1e-6
    p_bn = []
    for b in ORDER:
        y = torch.tensor([0 if l == b else 1 for l in lab])
        lin = E.train_expert_layer(e, y, 2, none_share=1 - TE.BIRD_SHARE)
        p_bn.append(F.softmax(lin((et - mu) / sd), 1).detach())
    sc = ST.Scorer(Y, F_id, S, ORDER, 8)
    print(f"{len(Y)} streamed test windows; {len(lab)} training (BirdNET: {e.shape[1]} numbers per window)\n")
    print(f"{'experts':34s} | {'calls found: new':>16s} {'old 8':>6s} {'short':>6s} {'long':>6s} | "
          f"{'right':>5s} {'wrong':>5s} {'false':>5s} {'unclr':>5s} | {'false/h':>7s}")
    for name, p in (("model4 backbone", c["p_new"]), ("BirdNET backbone", p_bn)):
        for n in (8, 11):
            for bar in (0.5, 0.6):
                sc.line(f"{n} on {name}, bar {bar}", ST.decide_sets([(p[i], [i], bar) for i in range(n)]))
    # per bird, 11 experts at 0.5
    for name, p in (("model4 backbone", c["p_new"]), ("BirdNET backbone", p_bn)):
        ans = ST.decide_sets([(p[i], [i], 0.5) for i in range(11)])
        calls = [(a, b, k) for a, b, k in sc.runs(ans) if k >= 0 and b > a]
        at = torch.full((len(ans),), -1)
        for a, b, k in calls:
            at[a:b + 1] = k
        print(f"\n{name}, 11 experts, bar 0.5, per bird: calls found, false calls")
        for k, b in enumerate(ORDER):
            runs = [(a, z) for a, z, v in sc.truth_runs if v == k]
            found = sum(bool((at[a:z + 1] == k).any()) for a, z in runs)
            false = sum(1 for a, z, v in calls if v == k and all(Y[i] == -1 for i in range(a, z + 1)))
            print(f"  {b:26s} {found / max(len(runs), 1):5.0%} {false:4d}")


if __name__ == "__main__":
    main()
