"""Yes/no features of a logged advert, shared by tm.py and disagree.py."""
import re


def load_oui(manuf):                          # address prefix -> short maker name
    oui = {}
    for l in open(manuf, encoding='utf-8', errors='replace'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2 and re.fullmatch(r'[0-9A-F]{2}(:[0-9A-F]{2}){2}', p[0].strip()):
            oui[p[0].strip()] = p[1].strip()
    return oui


def ads(h):                                   # (type, bytes) for each field of an advert
    b, i, out = bytes.fromhex(h), 0, []
    while i + 1 < len(b) and b[i]:
        out.append((b[i + 1], b[i + 2:i + 1 + b[i]]))
        i += 1 + b[i]
    return out


def feats(j, oui):
    f = set()
    pub = j['addr_type'].startswith('public')
    f.add('public' if pub else 'random')
    if j.get('fixed'): f.add('fixed')
    if j.get('connectable'): f.add('connectable')
    if pub: f.add('oui:' + oui.get(j['addr'][:8].upper(), '?'))
    for t, d in ads(j['adv'] + (j.get('rsp') or '')):
        if t == 0xFF and len(d) >= 2:
            cid = d[:2][::-1].hex()
            f.add('cid:' + cid)
            if len(d) >= 3: f.add(f'cid:{cid}:{d[2]:02x}')
            if len(d) >= 4: f.add(f'cid:{cid}:{d[2]:02x}{d[3]:02x}')
            f.add(f'mlen:{min(len(d), 30) // 5}')
        elif t in (2, 3):
            for k in range(0, len(d) - 1, 2): f.add('svc:' + d[k:k + 2][::-1].hex())
        elif t in (6, 7):
            for k in range(0, len(d) - 15, 16): f.add('uuid:' + d[k:k + 16][::-1].hex()[:8])
        elif t == 0x16 and len(d) >= 2:
            sid = d[:2][::-1].hex()
            f.add('sdata:' + sid)
            if len(d) >= 3: f.add(f'sdata:{sid}:{d[2]:02x}')
        elif t == 0x19 and len(d) == 2:
            f.add('appear:' + d[::-1].hex())
        elif t == 0x0A:
            f.add('txpower')
        elif t == 0x01 and d:
            f.add(f'flags:{d[0]:02x}')
    name = (j.get('name') or '').replace('\x00', '').strip().lower()
    if name:
        f.add('named')
        words = re.findall(r'[a-z]+', name)
        for w in words[:3]: f.add('word:' + w)
        f.add('start:' + name[:3])
        if re.fullmatch(r'[0-9a-f:_\- ]+', name): f.add('name:hexish')
        if re.search(r'\d{4,}', name): f.add('name:serial')
    else:
        f.add('noname')
    if not j['adv']: f.add('empty')
    return f
