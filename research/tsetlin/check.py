"""Pick 50 of the Tsetlin machine's confident Unknown calls, one per device, and print what each
advert sends with its IDs resolved to names, so each call can be checked by hand.

  python check.py sure.jsonl build/names [count]
"""
import json, random, re, sys

sure, names = sys.argv[1:3]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 50


def yaml_ids(path, key):
    out, v = {}, None
    for l in open(path, encoding='utf-8'):
        m = re.match(r'\s*- (?:value|uuid): 0x([0-9A-Fa-f]+)', l)
        if m: v = int(m.group(1), 16)
        m = re.match(r"\s*name: '?(.*?)'?\s*$", l)
        if m and v is not None: out[v], v = m.group(1), None
    return out


cid = yaml_ids(f'{names}/company_identifiers.yaml', 'value')
svc = yaml_ids(f'{names}/member_uuids.yaml', 'uuid')
oui = {}
for l in open(f'{names}/manuf', encoding='utf-8', errors='replace'):
    p = l.rstrip('\n').split('\t')
    if len(p) >= 3 and re.fullmatch(r'[0-9A-F]{2}(:[0-9A-F]{2}){2}', p[0].strip()):
        oui[p[0].strip()] = p[2].strip()

rows, seen = [], set()
for l in open(sure):
    j = json.loads(l)
    if j['addr'] not in seen:
        seen.add(j['addr'])
        rows.append(j)
random.seed(1)
pick = random.sample(rows, min(count, len(rows)))
print(f'{len(rows)} devices among the confident calls; checking {len(pick)}\n')
for n, j in enumerate(pick, 1):
    bits = [f"{j['addr_type']}{' fixed' if j.get('fixed') else ''}{' conn' if j.get('connectable') else ''}"]
    if j['addr_type'].startswith('public'):
        bits.append('oui ' + oui.get(j['addr'][:8].upper(), '?'))
    if j.get('name'): bits.append(f"name {j['name']!r}")
    if j.get('mfr_id'):
        bits.append(f"cid {j['mfr_id']} {cid.get(int(j['mfr_id'], 16), '?')} data {j.get('mfr_data', '')[:24]}")
    for u in j.get('uuids') or []:
        bits.append(f"svc {u} {svc.get(int(u, 16), '') if len(u) == 4 else ''}".rstrip())
    for u, d in (j.get('svc_data') or {}).items():
        bits.append(f"sdata {u} {svc.get(int(u, 16), '') if len(u) == 4 else ''} {d[:16]}")
    if j.get('appearance'): bits.append(f"appear {j['appearance']}")
    if len(bits) == 1: bits.append('adv ' + (j['adv'] or '(empty)'))
    print(f"{n:2}. {j['call']:20} lead {j['lead']:3} | " + ' | '.join(bits))
