"""The added-expert test as the app runs: whole recordings, a window every 1.5 s, calls of 2+ windows.

    .venv/bin/python research/birds/stream_test.py runs/birds/model4.pt data/birds/new [--expert runs/birds/expert3.pt] [--bars]

expert_test.py scores single windows, which prepare.py picked spread out through each recording.
Here every test-recordist recording (the 8 birds', the 3 new birds', and ESC-50's fold 1) is
streamed whole, as the board hears it: a 3 s window every 1.5 s, a bird counts at 0.5 or more,
and a call is 2 or more windows in a row naming the same bird (the app's rule).

Truth for each window is BirdNET's scores for all 11 birds (pick.py --new; the 8 birds' test
recordings are in data/birds/scores/test11.csv): a bird if it has 0.5 or more and no other
does; background if BirdNET gives none of the 11 even 0.05 (all of ESC-50 counts as background);
otherwise unclear. A call is right if BirdNET gives its bird 0.5 or more in one of its windows,
a false alarm if all its windows are background, a wrong bird if one of its windows is another
bird, else unclear. A bird is found if a call of it overlaps a run of windows where it is the truth.

The new expert is trained exactly as in expert_test.py (same windows, noise and seeds) and kept in
runs/birds/new_expert.pt, so later variations reuse it.
"""
import csv
import glob
import hashlib
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import expert_test as E  # noqa: E402
import train as T  # noqa: E402
from prepare import decode  # noqa: E402

ROOT = os.path.expanduser("~/dev/esp32-ai")
ESC = os.path.join(ROOT, "data", "noise", "ESC-50-master")
SR, WIN, HOP = 24000, 72000, 36000
MIN_WINDOWS = int(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 2   # windows in a row for a call


def train_new_expert(full, new_dir, cache):
    """expert_test.py's new expert, cached as (mu, sd, weight, bias)."""
    if os.path.exists(cache):
        return torch.load(cache)
    orows, OX = E.windows(T.DATA)
    nrows, NX = E.windows(new_dir)
    birds = full_birds_cache["birds"]
    new = sorted({r["label"] for r in nrows} - {"none"})
    old = birds[:-1]
    test_o = np.array([T.recordist_test(r["recordist"]) for r in orows])
    test_n = np.array([T.recordist_test(r["recordist"]) for r in nrows])
    tr_o, tr_n = np.nonzero(~test_o)[0], np.nonzero(~test_n)[0]
    g = [r["label"] for r in orows]
    none_o = tr_o[np.array([g[i] == "none" for i in tr_o])]
    feats = T.Features().to(T.DEV)
    parts = [E.run(full, OX, tr_o, feats)[0], E.run(full, NX, tr_n, feats)[0],
             E.run(full, OX, tr_o, feats, noise=(OX, none_o))[0], E.run(full, NX, tr_n, feats, noise=(OX, none_o))[0]]
    lab = [orows[i]["label"] for i in tr_o] + [nrows[i]["label"] for i in tr_n]
    y = torch.tensor([new.index(l) if l in new else len(new) for l in lab])
    y = torch.cat([y, y])
    e = torch.cat(parts)
    # as E.train_expert, keeping the layer
    mu, sd = e.mean(0), e.std(0) + 1e-6
    z = (e - mu) / sd
    n_out = len(new) + 1
    counts = torch.bincount(y, minlength=n_out).float()
    share = torch.full((n_out,), (1 - E.NONE_SHARE) / (n_out - 1))
    share[-1] = E.NONE_SHARE
    w = share / counts
    torch.manual_seed(0)
    lin = torch.nn.Linear(e.shape[1], n_out)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(800):
        loss = F.cross_entropy(lin(z), y, weight=w / w.mean(), label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = dict(mu=mu, sd=sd, weight=lin.weight.detach(), bias=lin.bias.detach(), new=new, old=old)
    torch.save(out, cache)
    return out


full_birds_cache = {}


def scores_from(csvs):
    s = defaultdict(lambda: defaultdict(dict))           # path -> start -> common name -> conf
    for f in csvs:
        for r in csv.DictReader(open(f)):
            s[os.path.abspath(r["input"])][round(float(r["start_time"]), 1)][r["species_name"].split("_")[1]] = float(r["confidence"])
    return s


def scored_files(csvs):
    out = []
    for f in csvs:
        out += [os.path.abspath(l) for l in open(f.rsplit(".", 1)[0] + ".files.txt").read().split("\n") if l]
    return out


def main():
    full, birds9 = E.load(sys.argv[1])
    full_birds_cache["birds"] = birds9
    paths = [sys.argv[i + 1] for i, v in enumerate(sys.argv) if v == "--expert"]
    if paths:   # experts trained by train.py --frozen (the same way as model4), e.g. one per bird
        exs = []
        for path in paths:
            ck = torch.load(path, map_location="cpu")
            last = max(int(k.split(".")[1]) for k in ck["state"] if k.startswith("body."))
            w = ck["state"][f"body.{last}.weight"].flatten(1)
            exs.append(dict(mu=torch.zeros(w.shape[1]), sd=torch.ones(w.shape[1]), weight=w,
                            bias=ck["state"][f"body.{last}.bias"], new=ck["birds"][:-1]))
        tag = f"{len(paths)}experts_" + hashlib.md5(" ".join(paths).encode()).hexdigest()[:8]
    else:   # expert_test.py's quick expert
        exs = [train_new_expert(full, sys.argv[2], os.path.join(T.RUNS, "new_expert.pt"))]
        tag = "quick"
    old = birds9[:8]                                        # the original 8: ids 0 to 7, as model4 orders them (a backbone trained on more birds lists them first)
    new = [b for ex in exs for b in ex["new"] if b not in old]
    print(f"{len(exs)} expert(s): " + "; ".join(", ".join(ex["new"]) for ex in exs))
    birds = old + new
    feats = T.Features().to(T.DEV)

    # the test recordings: (path, truth per window or None for all background)
    s_old = scores_from([os.path.join(T.DATA, "scores", "test11.csv")])
    new_csvs = sorted(glob.glob(os.path.join(T.DATA, "scores", "new_*.csv")))
    if any(b not in old + ["Australian Raven", "Pacific Koel", "Red Wattlebird"] for b in new):
        new_csvs += sorted(glob.glob(os.path.join(T.DATA, "scores", "new4_*.csv")))   # the second set of new birds
    if any(b in ("Masked Lapwing", "Silvereye", "Noisy Friarbird") for b in new):
        new_csvs += sorted(glob.glob(os.path.join(T.DATA, "scores", "new5_*.csv")))   # the third set
    if any(b in ("Willie Wagtail", "Little Wattlebird", "Australian King Parrot") for b in new):
        new_csvs += sorted(glob.glob(os.path.join(T.DATA, "scores", "new6_*.csv")))   # the fourth set
    s_new = scores_from(new_csvs)
    rec_of = {}
    for root in ("xc", "xc_new", "xc_new4", "xc_new5", "xc_new6"):
        for r in csv.DictReader(open(os.path.join(T.DATA, root, "credits.csv"))):
            rec_of[os.path.abspath(os.path.join(T.DATA, root, r["file"]))] = r["recordist"]
    files = [(p, s_old) for p in scored_files([os.path.join(T.DATA, "scores", "test11.csv")])]
    files += [(p, s_new) for p in scored_files(new_csvs) if T.recordist_test(rec_of[p])]
    heard = {os.path.abspath(r["input"]) for r in csv.DictReader(open(os.path.join(T.DATA, "scores", "esc50.csv")))}
    esc = [os.path.join(ESC, "audio", r["filename"]) for r in csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv")))
           if r["fold"] == "1" and r["category"] != "chirping_birds"]
    files += [(p, None) for p in esc if p not in heard]
    print(f"{len(files)} test recordings ({len(esc)} ESC-50 clips)", flush=True)

    bird_id = {n: i for i, n in enumerate(birds)}            # BirdNET's common names are the same as ours

    def truth(sc, t):
        d = sc.get(round(t, 1), {}) if sc is not None else {}
        if not d:
            return -1                                       # background
        top = [b for b, c in d.items() if c >= 0.5]
        return bird_id[top[0]] if len(top) == 1 else -2     # -2: unclear

    cache = os.path.join(T.RUNS, f"stream_cache_{tag}.pt")
    if os.path.exists(cache):
        c = torch.load(cache)
        p_old, p_new, Y, F_id, S = c["p_old"], c["p_new"], c["Y"], c["F_id"], c["S"]
    else:
        p_old, p_new, Y, F_id, S = stream(full, exs, files, truth, feats)
        torch.save(dict(p_old=p_old, p_new=p_new, Y=Y, F_id=F_id, S=S, files=[f for f, _ in files]), cache)
    print(f"{len(Y)} windows: {(Y >= 0).sum()} a bird, {(Y == -1).sum()} background, {(Y == -2).sum()} unclear; "
          f"{(Y == -1).sum() * 1.5 / 3600:.1f} h of background", flush=True)
    sc = Scorer(Y, F_id, S, birds, len(old))
    m4 = [(p_old, list(range(len(birds9) - 1)), 0.5)]          # the backbone model's own head (8 birds for model4)
    ex_sets = [(p, [bird_id[b] for b in ex["new"]], 0.5) for p, ex in zip(p_new, exs)]
    if paths:   # single-bird experts only, on the same frozen backbone
        base = [t for t, ex in zip(ex_sets, exs) if all(b in old for b in ex["new"])]
        first3 = ["Australian Raven", "Pacific Koel", "Red Wattlebird"]
        b11 = [t for t, ex in zip(ex_sets, exs) if all(b in old + first3 for b in ex["new"])]
        systems = [("model4 alone", m4), (f"{len(base)} experts (the 8)", base)]
        if len(b11) not in (len(base), len(ex_sets)):
            systems.append((f"{len(b11)} experts (8 + first 3)", b11))
        for n in (14, 17):
            if len(ex_sets) > n:
                systems.append((f"{n} experts", ex_sets[:n]))
        systems.append((f"{len(ex_sets)} experts (8 + new)", ex_sets))
    else:
        systems = [("model4 alone", m4), ("model4 + new expert", m4 + ex_sets)]
    if "--bars" in sys.argv:   # held in reserve (19 December)
        for bar in (0.6, 0.7, 0.8):
            systems.append((f"{systems[-1][0]}, bar {bar}", [(p, ids, bar) for p, ids, _ in systems[-1][1]]))
    print(f"\n{'system (bar 0.5)':26s} | {'calls found: new':>16s} {'old 8':>6s} {'short':>6s} {'long':>6s} | "
          f"{'right':>5s} {'wrong':>5s} {'false':>5s} {'unclr':>5s} | {'false/h':>7s}")
    for label, sets in systems:
        sc.line(label, decide_sets(sets))
    print("\nshort: BirdNET runs of 1 window (a lone call of up to about 3 s); long: 2 or more windows. "
          f"Runs: {sc.n_short} short, {sc.n_long} long (old and new birds together)")

    # What sets off the false alarms: the sound behind each false call, and the bird it was called
    cat = {r["filename"]: r["category"] for r in csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv")))}

    def source(path):
        if path.startswith(ESC):
            return "ESC-50 " + cat[os.path.basename(path)]
        return "quiet part of a " + os.path.basename(os.path.dirname(path)).replace("_", " ") + " recording"
    for label, sets in systems[:3]:
        ans = decide_sets(sets)
        calls = [(a, b, k) for a, b, k in sc.runs(ans) if k >= 0 and b > a and all(Y[i] == -1 for i in range(a, b + 1))]
        by_src, by_bird = defaultdict(int), defaultdict(int)
        for a, b, k in calls:
            by_src[source(files[int(F_id[a])][0])] += 1
            by_bird[birds[k]] += 1
        bg_src = defaultdict(int)
        for i in range(len(Y)):
            if Y[i] == -1:
                bg_src["ESC-50" if files[int(F_id[i])][0].startswith(ESC) else "quiet parts of bird recordings"] += 1
        print(f"\n{label}: {len(calls)} false calls. Called as: " + ", ".join(f"{b} {n}" for b, n in sorted(by_bird.items(), key=lambda x: -x[1])))
        for src, n in sorted(by_src.items(), key=lambda x: -x[1]):
            print(f"  {n:3d}  {src}")
    print("\nbackground windows: " + ", ".join(f"{k} {v}" for k, v in bg_src.items()))


def stream(full, exs, files, truth, feats):
    W_old, W_new, Y, F_id, S = [], [[] for _ in exs], [], [], []
    with torch.no_grad():
        for n, (path, table) in enumerate(files):
            sc = table.get(path, {}) if table is not None else None   # this recording's scores; None: ESC-50
            x = decode(path)
            starts = list(range(0, len(x) - WIN + 1, HOP))
            if not starts:
                continue
            xb = torch.from_numpy(np.stack([x[s:s + WIN] for s in starts]).astype(np.float32) / 32768)
            for i in range(0, len(xb), 128):
                e = full.body[:-1](feats(xb[i:i + 128].to(T.DEV)))
                W_old.append(F.softmax(full.body[-1](e).flatten(1), 1).cpu())
                for k, ex in enumerate(exs):   # each added expert on the same backbone output
                    W_new[k].append(F.softmax(((e.flatten(1).cpu() - ex["mu"]) / ex["sd"]) @ ex["weight"].T + ex["bias"], 1))
            for s in starts:
                Y.append(truth(sc, s / SR))
                F_id.append(n)
                S.append(sc.get(round(s / SR, 1), {}) if sc is not None else {})
            if n % 100 == 0:
                print(f"{n}/{len(files)} recordings", flush=True)
    return torch.cat(W_old), [torch.cat(w) for w in W_new], torch.tensor(Y), torch.tensor(F_id), S


def decide_sets(sets):
    """The app's rule: each expert names its most likely answer; the most confident bird that clears
    its expert's bar wins, else none (-1). sets: [(probs [N, n+1] with none last, global ids of its n birds, bar)]."""
    N = len(sets[0][0])
    ans, conf = torch.full((N,), -1), torch.zeros(N)
    for p, ids, bar in sets:
        c, k = p.max(1)
        ok = (k < p.shape[1] - 1) & (c >= bar) & (c > conf)
        ans[ok], conf[ok] = torch.tensor(ids)[k[ok]], c[ok]
    return ans


class Scorer:
    def __init__(self, Y, F_id, S, birds, n_old):
        self.Y, self.F, self.S, self.birds, self.n_old = Y, F_id, S, birds, n_old
        self.bg_hours = float((Y == -1).sum()) * 1.5 / 3600
        self.truth_runs = [r for r in self.runs(Y) if r[2] >= 0]
        self.n_short = sum(1 for a, b, _ in self.truth_runs if a == b)
        self.n_long = len(self.truth_runs) - self.n_short

    def runs(self, v):   # (first, last, value) of each run of equal values within one recording
        out, i = [], 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and self.F[j + 1] == self.F[i] and v[j + 1] == v[i]:
                j += 1
            out.append((i, j, int(v[i])))
            i = j + 1
        return out

    def line(self, label, ans):
        calls = [(a, b, k) for a, b, k in self.runs(ans) if k >= 0 and b - a + 1 >= MIN_WINDOWS]   # the app: 2+ in a row
        call_at = torch.full((len(ans),), -1)
        right = wrong = false = unclear = 0
        for a, b, k in calls:
            call_at[a:b + 1] = k
            if any(self.S[i].get(self.birds[k], 0) >= 0.5 for i in range(a, b + 1)):
                right += 1
            elif all(self.Y[i] == -1 for i in range(a, b + 1)):
                false += 1
            elif any(self.Y[i] >= 0 for i in range(a, b + 1)):
                wrong += 1
            else:
                unclear += 1
        hit = {}
        for a, b, k in self.truth_runs:
            key = ("new" if k >= self.n_old else "old", "short" if a == b else "long")
            n, h = hit.get(key, (0, 0))
            hit[key] = (n + 1, h + bool((call_at[a:b + 1] == k).any()))

        def share(*want):
            n = sum(v[0] for k, v in hit.items() if all(w in k for w in want))
            h = sum(v[1] for k, v in hit.items() if all(w in k for w in want))
            return f"{h / max(n, 1):.0%}"
        print(f"{label:26s} | {share('new'):>18s} {share('old'):>6s} {share('short'):>6s} {share('long'):>6s} | "
              f"{right:5d} {wrong:5d} {false:5d} {unclear:5d} | {false / self.bg_hours:7.1f}")


if __name__ == "__main__":
    main()
