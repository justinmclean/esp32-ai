"""Can a Tsetlin machine learn What's Around Me's sorting rules from the adverts themselves?

Each advert becomes a row of yes/no features (company ID, service IDs, name words, address
maker, ...). The label is the kind the app's hand-written rules give it (label.cpp). Devices
are split by address, so the test devices were never seen in training. The machine's clauses
are AND rules over the features, which can be read and set against the hand rules.

  python tm.py unknown.jsonl labels.txt manuf
"""
import collections, json, re, sys, zlib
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
labelled = [i for i, k in enumerate(kinds) if k != 'Unknown']
count = collections.Counter(x for i in labelled for x in F[i])
vocab = sorted(x for x, n in count.items() if n >= 3)
idx = {x: n for n, x in enumerate(vocab)}
X = np.zeros((len(rows), len(vocab)), dtype=np.uint32)
for i, f in enumerate(F):
    for x in f:
        if x in idx: X[i, idx[x]] = 1

kc = collections.Counter(kinds[i] for i in labelled)
classes = sorted(k for k, n in kc.items() if n >= 20)
cls = {k: n for n, k in enumerate(classes)}
use = [i for i in labelled if kinds[i] in cls]
y = np.array([cls[kinds[i]] for i in use], dtype=np.uint32)
use = np.array(use)
test = np.array([zlib.crc32(rows[i]['addr'].encode()) % 5 == 0 for i in use])   # by address
print(f'{len(rows)} adverts, {len(use)} labelled in {len(classes)} kinds, {len(vocab)} features; '
      f'train {(~test).sum()}, test {test.sum()}')

budget = int(sys.argv[4]) if len(sys.argv) > 4 else 2     # most features a clause may use
# Settings from sweep.py, tuned on validation devices, not the test ones.
clauses, T, s, epochs = (800, 25, 10.0, 40) if budget <= 2 else (400, 50, 5.0, 40)
tm = MultiClassTsetlinMachine(clauses, T, s, max_included_literals=budget)
print(f'{clauses} clauses a kind, T {T}, s {s}, at most {budget} features a clause')
for e in range(epochs):
    tm.fit(X[use[~test]], y[~test], epochs=1, incremental=True)
    if e % 10 == 9 or e == epochs - 1:
        print(f'epoch {e + 1}: train {(tm.predict(X[use[~test]]) == y[~test]).mean():.3f}  '
              f'test {(tm.predict(X[use[test]]) == y[test]).mean():.3f}')

pred = tm.predict(X[use[test]])
print('\nper kind on the test devices (right / total):')
for c, k in enumerate(classes):
    m = y[test] == c
    print(f'  {k:28} {(pred[m] == c).sum():4} / {m.sum()}')


def clause_text(c, j):                         # the features a clause ANDs together
    n = len(vocab)
    lits = [vocab[k] for k in range(n) if tm.ta_action(c, j, k)]
    lits += ['NOT ' + vocab[k] for k in range(n) if tm.ta_action(c, j, n + k)]
    return lits


print('\nstrongest positive clauses per kind (how many training adverts each fires on):')
Xtr = X[use[~test]]
for c, k in enumerate(classes):
    seen = collections.Counter()
    for j in range(0, clauses, 2):              # even clauses vote for the kind
        lits = clause_text(c, j)
        pos = [l for l in lits if not l.startswith('NOT ')]
        if not pos: continue
        hit = np.all(Xtr[:, [idx[l] for l in pos]] == 1, axis=1)
        for l in lits:
            if l.startswith('NOT '): hit &= Xtr[:, idx[l[4:]]] == 0
        seen[' AND '.join(lits)] = int((hit & (y[~test] == c)).sum())
    print(f'  {k}:')
    for txt, n in seen.most_common(3): print(f'    {n:4}  {txt}')

unk = np.array([i for i, k in enumerate(kinds) if k == 'Unknown'])
pu = tm.predict(X[unk])
print(f'\n{len(unk)} adverts the rules leave Unknown; the machine would call them:')
for c, n in collections.Counter(pu).most_common(): print(f'  {n:5}  {classes[c]}')


def votes(Xs):                                  # each kind's vote: clauses for, less clauses against
    out = tm.transform(Xs, inverted=False).reshape(len(Xs), len(classes), clauses).astype(int)
    sign = np.where(np.arange(clauses) % 2 == 0, 1, -1)
    return (out * sign).sum(axis=2)


def margin(v):                                  # how far the winner leads the runner-up
    s = np.sort(v, axis=1)
    return s[:, -1] - s[:, -2]


mt = margin(votes(X[use[test]]))
for cut in (0, T // 4, T // 2, T):
    m = mt >= cut
    print(f'test devices with a lead of {cut:3}+: {m.mean():.0%} of them, {(pred[m] == y[test][m]).mean():.1%} right')

vu = votes(X[unk])
mu = margin(vu)
sure = mu >= T // 2
print(f'\nUnknown adverts with a lead of {T // 2}+: {sure.sum()} of {len(unk)}. By what they send:')
groups = collections.defaultdict(list)
for i, v, ok in zip(unk, vu, sure):
    if not ok: continue
    f = F[i]
    key = sorted(x for x in f if x.startswith(('cid:', 'svc:', 'sdata:', 'uuid:')) and x.count(':') == 1)
    key = ' '.join(key[:3]) or ('name ' + (rows[i].get('name') or '').replace('\x00', '')[:20]) if key or rows[i].get('name') else '(nothing)'
    groups[(classes[int(np.argmax(v))], key)].append(i)
for (k, key), ii in sorted(groups.items(), key=lambda g: -len(g[1]))[:30]:
    print(f'  {len(ii):4}  {k:22} {key}')

if len(sys.argv) > 5:                           # write the confident Unknown calls for checking by hand
    with open(sys.argv[5], 'w') as out:
        for i, v, m in zip(unk, vu, mu):
            if m >= T // 2:
                out.write(json.dumps({'call': classes[int(np.argmax(v))], 'lead': int(m), **rows[i]}) + '\n')
