"""Download xeno-canto recordings of some birds for training: Australia, quality A or B.

    python3 -I research/birds/download.py data/birds/xc "Laughing Kookaburra=Dacelo novaeguineae" ...

Needs a xeno-canto API key (free, from your xeno-canto account page) in ~/.xeno-canto-key.
Saves OUT/<Bird_Name>/XC<id>.mp3 and OUT/credits.csv (recordist, licence, link, quality,
length and place of each file). Skips files already there, so it can be run again after a
failure. Recordings of restricted species (the Rainbow Lorikeet, for one) come with no audio
and are skipped.

Each recording keeps its own Creative Commons licence; many are No Derivatives or
Non-Commercial. They are used here for training only and never published.
"""
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request


def api(key, query, page):
    url = "https://xeno-canto.org/api/3/recordings?" + urllib.parse.urlencode(
        {"query": query, "key": key, "per_page": 500, "page": page})
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main():
    if len(sys.argv) < 3 or any("=" not in a for a in sys.argv[2:]):
        sys.exit(__doc__)
    root = sys.argv[1]
    birds = dict(a.split("=", 1) for a in sys.argv[2:])
    key = open(os.path.expanduser("~/.xeno-canto-key")).read().strip()
    rows, total, fails = [], 0, 0
    for name, sci in birds.items():
        g, s = sci.split()
        recs, page = [], 1
        while True:
            d = api(key, f"gen:{g} sp:{s} cnt:Australia", page)
            recs += d["recordings"]
            if page >= int(d["numPages"]):
                break
            page += 1
            time.sleep(1)
        ok = [r for r in recs if r["q"] in ("A", "B") and r.get("file")]
        folder = os.path.join(root, name.replace(" ", "_"))
        os.makedirs(folder, exist_ok=True)
        got = 0
        for r in ok:
            path = os.path.join(folder, f"XC{r['id']}.mp3")
            if not os.path.exists(path):
                try:
                    with urllib.request.urlopen(r["file"], timeout=120) as resp, open(path + ".part", "wb") as f:
                        f.write(resp.read())
                    os.replace(path + ".part", path)
                    time.sleep(0.5)
                except Exception as e:
                    fails += 1
                    print(f"  failed XC{r['id']}: {e}", flush=True)
                    continue
            got += 1
            total += os.path.getsize(path)
            lic = "https:" + r["lic"] if r["lic"].startswith("//") else r["lic"]
            rows.append(dict(bird=name, species=sci, id=f"XC{r['id']}", recordist=r["rec"], licence=lic,
                             url=f"https://xeno-canto.org/{r['id']}", quality=r["q"], length=r["length"],
                             lat=r.get("lat"), lon=r.get("lon"), file=os.path.relpath(path, root)))
        print(f"{name:26s} {got}/{len(ok)}  total so far {total / 1e6:.0f} MB", flush=True)
    with open(os.path.join(root, "credits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} files, {total / 1e6:.0f} MB, {fails} failed", flush=True)


if __name__ == "__main__":
    main()
