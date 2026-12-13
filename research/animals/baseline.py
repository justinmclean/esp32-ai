"""A no-model baseline for the animal questions: is the model adding anything over keyword
matching? Picks the passage sentence that shares the most words with the question, then a span
in it by the kind of question (a number and its unit, a colour, a place, a food), else the
first few words the question doesn't already contain. Scored like the model (exact and F1).

    python -I research/animals/baseline.py [runs/animals-qa-compare.json]

With the comparison file, also prints the model's scores by kind of question, on the same 404.
"""
import json
import re
import sys
from collections import Counter

STOP = set("""a an the of to in on at by for with from and or is are was were be been being it its
this that these those as about into than then there their they them he she his her what which who
whom whose when where why how do does did can could would should may might will has have had not
no one also very much many most some any other such only so up out its""".split())
COLOURS = set("""black white grey gray brown red orange yellow green blue purple pink golden silver
dark light pale bright reddish yellowish greenish bluish brownish greyish grayish olive tan cream
buff chestnut rusty""".split())
UNITS = set("""kg kilograms kilogram g grams gram lb pounds pound tonnes tons ton cm centimetres
centimeters centimetre centimeter mm millimetres millimeters m metres meters metre meter km
kilometres kilometers in inches inch ft feet foot years year months month weeks week days day
hours hour minutes minute eggs young species km/h mph percent %""".split())
NUM = re.compile(r"^(about|around|up|over|nearly|almost|to|between|\d[\d,.]*|\d+[–-]\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|hundred|thousand|million)$", re.I)


def words(s):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,%/–-]*", s)


def key(w):
    return w.lower().strip(".,;:'")


def sentences(p):
    return [s for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]


def best_sentence(q, passage, title):
    qk = {key(w) for w in words(q)} - STOP - {key(w) for w in words(title)}
    def score(s):
        sk = {key(w) for w in words(s)}
        return len(qk & sk) + 0.1 * len({w[:5] for w in qk} & {w[:5] for w in sk})
    return max(sentences(passage), key=score)


def clean(span):
    return span.strip(" ,.;:()")


def number_span(ws):
    for i, w in enumerate(ws):
        if re.match(r"^\d", w) or key(w) in {"one", "two", "three", "four", "five", "six", "seven",
                                             "eight", "nine", "ten", "twelve", "twenty"}:
            j = i
            while j > 0 and key(ws[j - 1]) in {"about", "around", "up", "to", "over", "nearly", "almost"}:
                j -= 1
            k = i + 1
            while k < len(ws) and NUM.match(key(ws[k])):
                k += 1
            if k < len(ws) and key(ws[k]) in UNITS:
                k += 1
            return " ".join(ws[j:k])
    return None


def colour_span(ws):
    for i, w in enumerate(ws):
        if key(w) in COLOURS:
            k = i + 1
            while k < len(ws) and (key(ws[k]) in COLOURS or key(ws[k]) in {"and", "or"}) and not w.endswith(","):
                k += 1
            while k > i + 1 and key(ws[k - 1]) in {"and", "or"}:
                k -= 1
            return " ".join(ws[i:k])
    return None


def after(ws, triggers, n=4):
    for i, w in enumerate(ws):
        if key(w) in triggers and i + 1 < len(ws):
            out = []
            for x in ws[i + 1:i + 1 + n]:
                out.append(x)
                if x.endswith((",", ".", ";")):
                    break
            return " ".join(out)
    return None


def answer(ex):
    q, title = ex["question"], ex["title"]
    s = best_sentence(q, ex["passage"], title)
    ws = words(s)
    ql = q.lower()
    span = None
    if re.match(r"^(how (much|many|long|big|heavy|tall|large|fast|old|far|wide|deep)|when|in what year|what year|what is the (size|length|weight|wingspan))", ql):
        span = number_span(ws)
    elif "colour" in ql or "color" in ql:
        span = colour_span(ws)
    elif ql.startswith("where"):
        span = after(ws, {"in", "on", "across", "throughout", "near"})
    elif re.search(r"\b(eat|eats|feed|feeds|food|diet|hunt|hunts|prey)\b", ql):
        span = after(ws, {"eat", "eats", "eating", "on", "mostly", "mainly"})
    if not span:                                 # the first words the question doesn't have
        qk = {key(w) for w in words(q)} | {key(w) for w in words(title)}
        run = []
        for w in ws:
            if key(w) in qk or key(w) in STOP:
                if run:
                    break
                continue
            run.append(w)
            if len(run) == 3 or w.endswith(","):
                break
        span = " ".join(run)
    return clean(span), s


def norm(s):
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


def f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    c = sum((Counter(a) & Counter(b)).values())
    return 0 if not c else 2 * c / (len(a) + len(b))


def kind(q):
    ql = q.lower()
    if re.match(r"^(how (much|many|long|big|heavy|tall|large|fast|old|far|wide|deep)|when|in what year|what year)", ql):
        return "number"
    if "colour" in ql or "color" in ql:
        return "colour"
    if ql.startswith("where"):
        return "where"
    if re.search(r"\b(eat|eats|feed|feeds|food|diet|hunt|hunts|prey)\b", ql):
        return "food"
    return "other"


def main(compare=None):
    old = [e for e in map(json.loads, open("artifacts/animals/qa.jsonl")) if e["split"] == "test"]
    new = [e for e in map(json.loads, open("artifacts/animals_all/qa.jsonl")) if e["split"] == "test"]
    for name, xs in (("old 404", old), ("new 701", new)):
        got = [answer(e) for e in xs]
        ex = sum(norm(a) == norm(e["answer"]) for (a, _), e in zip(got, xs)) / len(xs)
        f = sum(f1(a, e["answer"]) for (a, _), e in zip(got, xs)) / len(xs)
        hit = sum(norm(e["answer"]) in norm(s) for (_, s), e in zip(got, xs)) / len(xs)
        print(f"keyword baseline, {name}: exact {ex:.1%}, F1 {f:.1%}; chosen sentence holds the answer {hit:.1%}")
    if compare:
        runs = json.load(open(compare))
        print("\nBy kind of question, old 404: exact (F1)")
        cols = [("keyword", [answer(e)[0] for e in old])]
        for k, v in runs.items():
            if k.endswith("old 404"):
                cols.append((k.split(" | ")[0], [r["got"] for r in v]))
        print(f"{'kind':8s} {'n':>4s}  " + "  ".join(f"{c:>22s}" for c, _ in cols))
        for kd in ("number", "colour", "where", "food", "other", "all"):
            idx = [i for i, e in enumerate(old) if kd == "all" or kind(e["question"]) == kd]
            cells = []
            for _, got in cols:
                ex = sum(norm(got[i]) == norm(old[i]["answer"]) for i in idx) / len(idx)
                f = sum(f1(got[i], old[i]["answer"]) for i in idx) / len(idx)
                cells.append(f"{ex:6.1%} ({f:5.1%})")
            print(f"{kd:8s} {len(idx):4d}  " + "  ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main(*sys.argv[1:2])
