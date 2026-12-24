"""Where does the Tsetlin machine confidently disagree with the hand-written rules?

Every sorted advert gets a prediction from a machine that never saw its device: the devices
are split five ways by address and each fifth is predicted by a machine trained on the rest.
Adverts where the machine leads by a wide margin but names a different kind from the rules
are listed, grouped by what they send, as places a rule may be wrong.

  python disagree.py log.jsonl labels.txt manuf [min lead] > out.txt
"""
import collections, json, sys, zlib
from multiprocessing import Pool
import numpy as np
from pyTsetlinMachine.tm import MultiClassTsetlinMachine
from features import load_oui, feats

log, labfile, manuf = sys.argv[1:4]
cut = int(sys.argv[4]) if len(sys.argv) > 4 else 25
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
clauses, T, s, epochs = 400, 50, 5.0, 40     # from sweep.py, no clause limit


def run(k):                                    # train on four fifths, vote on the fifth
    tm = MultiClassTsetlinMachine(clauses, T, s)
    tm.fit(X[use[fold != k]], y[fold != k], epochs=epochs)
    Xs = X[use[fold == k]]
    out = tm.transform(Xs, inverted=False).reshape(len(Xs), len(classes), clauses).astype(int)
    return (out * np.where(np.arange(clauses) % 2 == 0, 1, -1)).sum(axis=2)


if __name__ == '__main__':                     # macOS starts workers by rerunning this file
    with Pool(5) as p:
        parts = p.map(run, range(5))
    v = np.zeros((len(use), len(classes)), dtype=int)
    for k in range(5): v[fold == k] = parts[k]
    pred = v.argmax(axis=1)
    srt = np.sort(v, axis=1)
    lead = srt[:, -1] - srt[:, -2]
    print(f'{len(use)} sorted adverts in {len(classes)} kinds; machine agrees on {(pred == y).mean():.1%}')
    bad = (pred != y) & (lead >= cut)
    print(f'confident disagreements (lead {cut}+): {bad.sum()} adverts, '
          f'{len({rows[use[i]]["addr"] for i in np.where(bad)[0]})} addresses\n')
    groups = collections.defaultdict(list)
    for i in np.where(bad)[0]:
        j = rows[use[i]]
        groups[(labels[use[i]], classes[pred[i]])].append(i)
    for (rule, mach), ii in sorted(groups.items(), key=lambda g: -len(g[1])):
        addrs = {rows[use[i]]['addr'] for i in ii}
        print(f'{len(ii):4} adverts, {len(addrs):3} addresses   rules: {rule:40}  machine: {mach}')
        ex = collections.Counter()
        for i in ii:
            f = F[use[i]]
            key = ' '.join(sorted(x for x in f if x.startswith(('cid:', 'svc:', 'sdata:', 'uuid:', 'oui:', 'word:'))
                                  and (x.count(':') == 1 or x.startswith('oui:')))[:5])
            ex[key or '(nothing)'] += 1
        for key, n in ex.most_common(3): print(f'        {n:4}  {key}')
