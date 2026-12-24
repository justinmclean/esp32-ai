"""Tune the Tsetlin machine's settings without touching the test devices.

Devices are split five ways by address, as in tm.py: the fifth tm.py tests on is left out
here. Of the rest, one fifth is for validation and three for training. Stage 1 tries clause
counts and s at T 50; stage 2 tries T at the best of those. Both clause limits are tuned.

  python sweep.py log.jsonl labels.txt manuf
"""
import collections, itertools, json, sys, time, zlib
from multiprocessing import Pool
import numpy as np
from pyTsetlinMachine.tm import MultiClassTsetlinMachine
from features import load_oui, feats

log, labfile, manuf = sys.argv[1:4]
rows = [json.loads(l) for l in open(log) if l.strip()]
labels = open(labfile).read().splitlines()[:len(rows)]
assert len(labels) == len(rows)
kinds = [l.split(' (')[0] for l in labels]
oui = load_oui(manuf)
F = [feats(j, oui) for j in rows]
count = collections.Counter(x for i, k in enumerate(kinds) if k != 'Unknown' for x in F[i])
vocab = sorted(x for x, n in count.items() if n >= 3)
idx = {x: n for n, x in enumerate(vocab)}
X = np.zeros((len(rows), len(vocab)), dtype=np.uint32)
for i, f in enumerate(F):
    for x in f:
        if x in idx: X[i, idx[x]] = 1
kc = collections.Counter(k for k in kinds if k != 'Unknown')
classes = sorted(k for k, n in kc.items() if n >= 20)
cls = {k: n for n, k in enumerate(classes)}
use = np.array([i for i, k in enumerate(kinds) if k in cls])
y = np.array([cls[kinds[i]] for i in use], dtype=np.uint32)
fold = np.array([zlib.crc32(rows[i]['addr'].encode()) % 5 for i in use])
train, val = fold >= 2, fold == 1                 # fold 0 is tm.py's test set: not used here
epochs = 40


def run(cfg):
    clauses, T, s, budget = cfg
    t = time.time()
    kw = {'max_included_literals': budget} if budget else {}
    tm = MultiClassTsetlinMachine(clauses, T, s, **kw)
    tm.fit(X[use[train]], y[train], epochs=epochs)
    return cfg, float((tm.predict(X[use[val]]) == y[val]).mean()), time.time() - t


def show(results):
    for (c, T, s, b), acc, secs in sorted(results, key=lambda r: -r[1]):
        print(f'  clauses {c:4}  T {T:3}  s {s:4}  limit {b or "none":4}  val {acc:.3f}  ({secs:.0f} s)')


if __name__ == '__main__':                        # macOS starts workers by rerunning this file
    print(f'{train.sum()} training, {val.sum()} validation adverts in {len(classes)} kinds')
    with Pool(8) as p:
        stage1 = p.map(run, [(c, 50, s, b) for b in (2, None) for c in (100, 200, 400, 800)
                             for s in (2.5, 5.0, 10.0)])
        print('stage 1: clauses and s, at T 50')
        show(stage1)
        best = {b: max((r for r in stage1 if r[0][3] == b), key=lambda r: r[1])[0] for b in (2, None)}
        stage2 = p.map(run, [(best[b][0], T, best[b][2], b) for b in (2, None) for T in (25, 100, 200)])
        print('stage 2: T, at the best clauses and s')
        show(stage2)
    for b in (2, None):
        win = max((r for r in stage1 + stage2 if r[0][3] == b), key=lambda r: r[1])
        print(f'best with limit {b or "none"}: clauses {win[0][0]}, T {win[0][1]}, s {win[0][2]}, val {win[1]:.3f}')
