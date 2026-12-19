"""Does an expert added on model4's frozen backbone work for birds it never heard?

    .venv/bin/python research/birds/expert_test.py runs/birds/model4.pt data/birds/new

data/birds/new: windows of birds not among the 8 (prepare.py --xc data/birds/xc_new), with
"none" windows from those recordings. The new expert is what the app would load from the SD
card: one 1x1 layer from the backbone's 176 numbers to the new birds and "none". It is trained
on the backbone's output for training recordists' windows: the new birds as themselves, and as
"none" every other window (the 8 birds' and the "none" windows, old and new), each also with
background mixed in. The backbone is not changed.

Tested on test recordists only (train.py's split), as the app runs: the built-in expert and the
new one on every window, the most confident bird wins at 0.5 or more, else none. Against
model4 alone, and the same new expert on a random, untrained backbone (what the backbone adds).
"""
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402

CONF = 0.5
NONE_SHARE = 0.4   # as train.py: "none" is this share of the expert's training


def load(path):
    ck = torch.load(path, map_location="cpu")
    net = T.Net(len(ck["birds"]), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"])
    return net.eval().to(T.DEV), ck["birds"]


def windows(d):
    return list(csv.DictReader(open(os.path.join(d, "windows.csv")))), np.load(os.path.join(d, "windows.npy"), mmap_mode="r")


def run(net, X, idx, feats, noise=None, seed=1):
    """The backbone's output [N, 176] and the built-in expert's softmax; noise: (X, idx) to mix in."""
    emb, out = [], []
    backbone, head = net.body[:-1], net.body[-1]
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            x = torch.from_numpy(X[np.sort(idx[i:i + 256])].astype(np.float32) / 32768)
            if noise is not None:   # background 0 to 20 dB below the window, as train.py mixes it
                NX, nidx = noise
                n = torch.from_numpy(NX[np.sort(rng.choice(nidx, len(x)))].astype(np.float32) / 32768)
                snr = torch.from_numpy(rng.uniform(0, 20, len(x)).astype(np.float32))
                ps, pn = x.pow(2).mean(1).clamp(min=1e-10), n.pow(2).mean(1).clamp(min=1e-10)
                x = x + n * torch.sqrt(ps / pn / 10 ** (snr / 10))[:, None]
            e = backbone(feats(x.to(T.DEV)))
            emb.append(e.flatten(1).cpu())
            out.append(F.softmax(head(e).flatten(1), 1).cpu())
    return torch.cat(emb), torch.cat(out)


def train_expert(e, y, n_out):
    """One 1x1 layer (a linear map) on standardised backbone output; "none" is the last answer."""
    mu, sd = e.mean(0), e.std(0) + 1e-6
    lin = train_expert_layer(e, y, n_out)
    return lambda e2: F.softmax(lin((e2 - mu) / sd), 1).detach()


def train_expert_layer(e, y, n_out, none_share=NONE_SHARE):
    """The layer itself, trained on (e - mean) / std of e."""
    mu, sd = e.mean(0), e.std(0) + 1e-6
    z = (e - mu) / sd
    counts = torch.bincount(y, minlength=n_out).float()
    share = torch.full((n_out,), (1 - none_share) / (n_out - 1))
    share[-1] = none_share
    w = share / counts
    torch.manual_seed(0)
    lin = torch.nn.Linear(e.shape[1], n_out)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(800):
        loss = F.cross_entropy(lin(z), y, weight=w / w.mean(), label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lin


def decide(prob_sets):
    """The app's rule. prob_sets: [(probs [N, n+1], global ids of its n birds)] -> id or -1."""
    N = len(prob_sets[0][0])
    ans, conf = torch.full((N,), -1), torch.zeros(N)
    for p, ids in prob_sets:
        c, k = p.max(1)
        better = (k < p.shape[1] - 1) & (c > conf)
        ans[better] = torch.tensor(ids)[k[better]]
        conf[better] = c[better]
    ans[conf < CONF] = -1
    return ans


def main():
    full, full_birds = load(sys.argv[1])
    old = full_birds[:-1]
    orows, OX = windows(T.DATA)
    nrows, NX = windows(sys.argv[2])
    new = sorted({r["label"] for r in nrows} - {"none"})
    birds = old + new                                    # global ids; -1 is none
    print(f"new birds: {', '.join(new)}")

    def gid(r):
        return birds.index(r["label"]) if r["label"] != "none" else -1
    test_o = np.array([T.recordist_test(r["recordist"]) for r in orows])
    test_n = np.array([T.recordist_test(r["recordist"]) for r in nrows])
    tr_o, te_o = np.nonzero(~test_o)[0], np.nonzero(test_o)[0]
    tr_n, te_n = np.nonzero(~test_n)[0], np.nonzero(test_n)[0]
    g_o = torch.tensor([gid(r) for r in orows])
    g_n = torch.tensor([gid(r) for r in nrows])
    for b in new:
        k = birds.index(b)
        print(f"  {b:20s} train {(g_n[tr_n] == k).sum():5d}  test {(g_n[te_n] == k).sum():5d} windows")
    none_o = tr_o[(g_o[tr_o] < 0).numpy()]
    feats = T.Features().to(T.DEV)

    # the expert's answers: the new birds, then none (everything else)
    def local(g):
        return torch.tensor([new.index(birds[i]) if i >= len(old) else len(new) for i in g.tolist()])
    y_tr = local(torch.cat([g_o[tr_o], g_n[tr_n]]))
    y_tr = torch.cat([y_tr, y_tr])                       # clean and noisy copies
    yt = torch.cat([g_o[te_o], g_n[te_n]])
    new_ids = list(range(len(old), len(birds)))

    torch.manual_seed(0)
    rand = T.Net(len(full_birds), full.body[0].out_channels / 16, full.body[-1].in_channels).eval().to(T.DEV)
    res = {}
    for name, net in (("model4", full), ("random", rand)):
        parts = []
        for X, idx in ((OX, tr_o), (NX, tr_n)):
            parts.append(run(net, X, idx, feats)[0])
        for X, idx in ((OX, tr_o), (NX, tr_n)):
            parts.append(run(net, X, idx, feats, noise=(OX, none_o))[0])
        expert = train_expert(torch.cat(parts), y_tr, len(new) + 1)
        if name == "model4":   # one head for all 11 birds on the same frozen backbone, in place of 2 experts
            g_tr = torch.cat([g_o[tr_o], g_n[tr_n]])
            y_all = torch.where(g_tr < 0, torch.tensor(len(birds)), g_tr)
            one = train_expert(torch.cat(parts), torch.cat([y_all, y_all]), len(birds) + 1)
        e1, p1 = run(net, OX, te_o, feats)
        e2, p2 = run(net, NX, te_n, feats)
        res[name] = (expert(torch.cat([e1, e2])), torch.cat([p1, p2]))
        if name == "model4":
            res["one"] = one(torch.cat([e1, e2]))
        print(f"{name} backbone: expert trained on {len(y_tr)} windows", flush=True)

    def report(label, ans):
        out = [f"{label:32s} all {(ans == yt).float().mean():6.1%}"]
        is_new = yt >= len(old)
        out.append(f"new 3 {(ans[is_new] == yt[is_new]).float().mean():6.1%} (")
        out[-1] += " ".join(f"{b.split()[-1]} {(ans[yt == birds.index(b)] == birds.index(b)).float().mean():.0%}" for b in new) + ")"
        is_old = (yt >= 0) & ~is_new
        out.append(f"old 8 {(ans[is_old] == yt[is_old]).float().mean():6.1%}")
        out.append(f"false alarms {(ans[yt < 0] >= 0).float().mean():5.1%}")
        print("  ".join(out))

    print(f"\nTest recordists, {len(yt)} windows. Rule: most confident bird at {CONF} or more, else none.")
    p_new, p_old = res["model4"]
    report("model4 alone", decide([(p_old, list(range(len(old))))]))
    report("model4 + new expert", decide([(p_old, list(range(len(old)))), (p_new, new_ids)]))
    report("model4 backbone, one 11-bird head", decide([(res["one"], list(range(len(birds))))]))
    report("model4 + expert on random backbone", decide([(p_old, list(range(len(old)))), (res["random"][0], new_ids)]))

    is_new = yt >= len(old)
    named = decide([(p_old, list(range(len(old))))])[is_new]
    print(f"\nmodel4 alone on the new birds' windows: {(named >= 0).float().mean():.0%} named as one of the 8 "
          f"(each would be a wrong call in the log)")
    ans = decide([(p_old, list(range(len(old)))), (p_new, new_ids)])
    print("With the new expert, the new birds' windows came out as:")
    for b in new:
        m = yt == birds.index(b)
        a = ans[m]
        print(f"  {b:20s} right {(a == birds.index(b)).float().mean():5.0%}  none {(a < 0).float().mean():5.0%}  "
              f"an old bird {((a >= 0) & (a < len(old))).float().mean():5.0%}  another new bird "
              f"{((a >= len(old)) & (a != birds.index(b))).float().mean():5.0%}   ({int(m.sum())} windows)")


if __name__ == "__main__":
    main()
