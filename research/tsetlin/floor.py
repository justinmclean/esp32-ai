"""Does a floor on the winning kind's positive clause votes let the machine say "don't know"?

A dev.to comment suggested it: the machine's confidence is the lead of the top kind's vote
over the runner-up, and that lead stays big on adverts that send nothing but flags, because
most such adverts in training were Android. A floor on how many of the winner's positive
clauses fire would reject those, if they fire few.

Same features, split and settings as tm.py. For each floor, reports how much of the test
set it keeps and how often the kept ones are right, and how many Unknown adverts stay
confident, split into empty adverts (no name, company, service, UUID or transmit power)
and the rest.

  python floor.py log.jsonl labels.txt manuf [seed]

pyTsetlinMachine draws from C rand() and never seeds it, so every run is the same unless a
seed is given: it is passed to srand() before training.
"""
import collections, ctypes, json, sys, zlib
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
use = np.array([i for i in labelled if kinds[i] in cls])
y = np.array([cls[kinds[i]] for i in use], dtype=np.uint32)
test = np.array([zlib.crc32(rows[i]['addr'].encode()) % 5 == 0 for i in use])


def empty(j):
    return not (j.get('name') or j.get('mfr_id') or j.get('uuids') or j.get('svc_data')
                or j.get('tx_power') or j.get('appearance'))


if len(sys.argv) > 4:
    ctypes.CDLL(None).srand(int(sys.argv[4]))
clauses, T, s, epochs = 800, 25, 10.0, 40          # tm.py's tuned settings, 2 features a clause
tm = MultiClassTsetlinMachine(clauses, T, s, max_included_literals=2)
for e in range(epochs):
    tm.fit(X[use[~test]], y[~test], epochs=1, incremental=True)
print(f'{len(use)} labelled adverts in {len(classes)} kinds; test {test.sum()}')


def votes(Xs):
    out = tm.transform(Xs, inverted=False).reshape(len(Xs), len(classes), clauses).astype(int)
    pos = out[:, :, 0::2].sum(axis=2)               # even clauses vote for the kind
    neg = out[:, :, 1::2].sum(axis=2)
    return pos - neg, pos


def stats(Xs):
    v, pos = votes(Xs)
    win = v.argmax(axis=1)
    srt = np.sort(v, axis=1)
    return win, srt[:, -1] - srt[:, -2], pos[np.arange(len(Xs)), win]


wt, lead_t, pos_t = stats(X[use[test]])
yt = y[test]
emp_t = np.array([empty(rows[i]) for i in use[test]])
unk = np.array([i for i, k in enumerate(kinds) if k == 'Unknown'])
wu, lead_u, pos_u = stats(X[unk])
emp_u = np.array([empty(rows[i]) for i in unk])
print(f'Unknown adverts: {len(unk)}, of which empty {emp_u.sum()}')
print(f'test adverts: {len(yt)}, of which empty {emp_t.sum()} '
      f'({(wt[emp_t] == yt[emp_t]).mean():.0%} of those right)')
print('\nwinner\'s positive clauses firing, median: '
      f'empty Unknown {np.median(pos_u[emp_u]):.0f}, other Unknown {np.median(pos_u[~emp_u]):.0f}, '
      f'empty test {np.median(pos_t[emp_t]):.0f}, other test {np.median(pos_t[~emp_t]):.0f}')

cut = T // 2                                         # tm.py's "confident" lead
print(f'\nconfident = lead {cut}+, as in the article; then also a floor on positive clauses')
print('floor  test kept  right   empty test kept   Unknown confident: empty  other')
for floor in (0, 20, 25, 30, 32, 34, 36, 38, 40, 45, 50, 60):
    kt = (lead_t >= cut) & (pos_t >= floor)
    ku = (lead_u >= cut) & (pos_u >= floor)
    print(f'{floor:5}  {kt.mean():8.0%}  {(wt[kt] == yt[kt]).mean():5.1%}   '
          f'{(kt & emp_t).sum():5} of {emp_t.sum():4}   '
          f'{(ku & emp_u).sum():21} of {emp_u.sum()}  {(ku & ~emp_u).sum():5} of {(~emp_u).sum()}')
