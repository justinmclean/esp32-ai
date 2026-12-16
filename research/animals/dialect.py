"""An Australian English LoRA add-on: the base model learnt mostly US text, so the add-on is
trained on Australian text only and "lora off" is the US setting.

    python -I research/animals/dialect.py artifacts/tinymoe \
        --fineweb artifacts/fineweb/000_00000.parquet --rank 8 --out lora_au_r8

Training text, all converted to Australian English by spelling() below (VarCon's spellings,
from varcon_au.tsv, and hand-written everyday words):
- the animal articles (artifacts/animals_all/articles.jsonl), for spelling in the model's
  own subject: colour, grey, behaviour, organise, travelled, defence, moult;
- FineWeb (--fineweb; general web text, mostly American), for spelling and everyday words in
  adult text: favourite, centre, organisation, biscuits, holiday, car park, petrol;
- TinyStories (--stories; American children's stories), now optional: its changes are mostly
  mum, mummy and lollies, and it has few of the adult words. --mum takes only its sentences
  with Mom capitalised (Thanks, Mom), which FineWeb hardly has.
Training pairs are capped at --per-word for each changed word, so no word swamps the rest.
Keep pairs (--keep-pairs a batch; see KEEP) push the other way, where the US-looking word is
right as it is: they agreed to license it, natural gas, fall asleep, Pearl Harbor.

Training, by default (--loss pairs), is on each changed sentence in both forms. The add-on is
pushed to find the Australian form's differing tokens (organise's "ise", mum) more likely than
the US form's, so it learns to pick one over the other there and nothing more. The margin is
outright, not against how the base model rates the two as DPO's is: with DPO's, the add-on
only had to lean less US than the base did, and the base leans so far (5 to 17 nats on these
words) that it still picked the US form 72% of the time. On every other token, of both forms and of
sentences the conversion didn't change, it's held to the base model's predictions (the KL
divergence, weighted by --keep), so it leaves the rest alone.

--loss focused (the second try) instead used the usual loss on the Australian differing tokens:
that learnt "say mum, biscuit and lollies more", and put them where they don't belong.
--plain trains on the running text, as an ordinary fine-tune does (the first try: it learnt the
stories' style more than the dialect).

Scoring: held-out sentences that the conversion changed, each scored as written (US) and
converted (Australian). "AU preferred" is how often the Australian one is more likely. Also
hand-written pairs in new sentences, and two checks that the add-on doesn't harm the rest:
the loss on held-out sentences the conversion didn't change, and on wiki.txt, general text
neither source is like.
"""
import argparse
import difflib
import json
import math
import os
import random
import re
import sys
import time
import zlib

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from finetune import DEV, save_safetensors  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from lora import LoraNet, make_lora, round_rows  # noqa: E402
from dense import DenseNet  # noqa: E402

def load_spellings(path=os.path.join(HERE, "varcon_au.tsv")):
    """US to Australian spellings from VarCon (see varcon_au.py): colour, centre, organise, enrol."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.startswith("#"):
            us, au = line.rstrip("\n").split("\t")
            out[us] = au
    return out


SPELL = load_spellings()
# VarCon leaves gray alone because the unit of radiation is spelt the same in both; the colour
# is common enough to swap anyway.
SPELL.update({"gray": "grey", "grays": "greys", "grayer": "greyer", "grayest": "greyest",
              "grayish": "greyish", "graying": "greying"})
# Everyday words, which VarCon doesn't give for Australian English.
WORDS = {
    "mom": "mum", "moms": "mums", "math": "maths",
    # Everyday words. Phrases with "a" come first so "a candy" becomes "a lolly", not "a lollies".
    "mommy": "mummy", "mommies": "mummies", "momma": "mum", "sidewalk": "footpath",
    "sidewalks": "footpaths", "a candy": "a lolly", "candy bar": "chocolate bar", "candy": "lollies",
    "candies": "lollies", "cookie": "biscuit", "cookies": "biscuits", "trash can": "rubbish bin",
    "trash": "rubbish", "garbage": "rubbish", "vacation": "holiday", "vacations": "holidays",
    "flashlight": "torch", "flashlights": "torches", "diaper": "nappy", "diapers": "nappies",
    "sweater": "jumper", "sweaters": "jumpers", "parking lot": "car park", "gas station": "petrol station",
    "gasoline": "petrol", "cell phone": "mobile phone", "zip code": "postcode", "stroller": "pram",
    "pacifier": "dummy", "popsicle": "icy pole", "popsicles": "icy poles", "french fries": "chips",
    "faucet": "tap", "mailbox": "letterbox", "mailman": "postman", "restroom": "toilet",
    "pickup truck": "ute", "grocery store": "supermarket", "the store": "the shop", "a store": "a shop",
    # Errands are plural in Australia: go to the shops, at the shops.
    "to the store": "to the shops", "at the store": "at the shops",
    "toy store": "toy shop", "candy store": "lolly shop", "in the fall": "in autumn", "this fall": "this autumn",
    "last fall": "last autumn", "every fall": "every autumn", "fall leaves": "autumn leaves",
}
SINGLE = {**SPELL, **{k: v for k, v in WORDS.items() if " " not in k}}
PHRASE_RX = re.compile(r"\b(" + "|".join(sorted((k for k in WORDS if " " in k), key=len, reverse=True)) + r")\b(?!['\u2019])", re.I)
WORD_RX = re.compile(r"\b[A-Za-z]+\b")
# A capitalised word mid-sentence is most likely a name (Cancer Center, Department of Labor) and
# is left alone; these are the exceptions ("Love, Mom").
ANY_CASE = {"mom", "moms", "mommy", "mommies", "momma"}


def _starts_sentence(text, i):
    j = i
    while j > 0 and text[j - 1] in " \t\"'\u201c\u2018(":
        j -= 1
    return j == 0 or text[j - 1] in ".!?:\n"


# Words whose Australian form depends on the sense, so VarCon and WORDS leave them alone; each is
# swapped only where the words round it settle the sense.
# tire/tyre: tire is also the verb (he tires easily), so only next to a wheel word.
WHEEL = r"car|cars|bike|bikes|bicycle|truck|trucks|vehicle|wheel|wheels|flat|spare|front|rear|snow|winter|tread|pressure|rubber"
# After a determiner or a word only a tyre takes it's the noun too: the tires, new tires, rotate the tires.
TIRE_BY = (r"the|your|my|his|her|their|our|its|these|those|new|old|used|worn|bald|four|two|all-season|all-terrain|"
           r"radial|tubeless|racing|knobby|replacement|replace|replaced|replacing|rotate|rotated|rotating|inflate|"
           r"inflated|inflating|deflated")
TIRE_RX = re.compile(rf"\b(?:(?:{WHEEL})(?:'s|s')?\s+(?:\w+\s+)?)(tires?)\b|\b(tires?)(?=\s+(?:pressure|tread|rotation|shop|iron|change|changes)\b)|"
                     rf"\b(?:{TIRE_BY})\s+(tires?)\b|\b(tires?)(?=\s+(?:and|&)\s+(?:wheels|rims)\b)", re.I)
# story/storey: only the floors of a building, after a number with a hyphen (a ten-story tower),
# or a number next to a building word (a two story house, the hotel has 12 stories).
NUM = (r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
       r"sixty|hundred|multi|single|double|split|several|many|few")
BLDG = (r"building|buildings|house|houses|home|homes|structure|structures|tower|towers|apartment|apartments|block|"
        r"blocks|hotel|hotels|hospital|school|church|office|offices|mansion|townhouse|warehouse|garage|skyscraper")
STOREY_RX = re.compile(rf"\b(?:{NUM})-(story|stories)\b|\b(?:{NUM})\s+(story|stories)(?=\s+(?:{BLDG}|tall|high)\b)|"
                       rf"\b(stories)(?=\s+tall\b)|\b(?:{BLDG})\b(?:\s+\w+){{0,3}}?\s+(?:{NUM})\s+(story|stories)\b", re.I)
# curb/kerb: curb is also the verb (curb spending) and a restraint (a curb on), so only the edge of
# the road: after the, a, onto, off, along, and in curbside, curbstone.
KERB_RX = re.compile(r"\b(?:the|a|onto|off|from|along|over)\s+(curbs?)\b(?!\s+(?:on|to)\b)|\b(curbside|curbstones?)\b|"
                     r"\b(curbs?)(?=\s+(?:cut|cuts|ramp|ramps|appeal)\b)", re.I)
# license/licence: Australians write license for the verb, licence for the noun; after a determiner
# or a kind of licence it's the noun.
LICENCE_RX = re.compile(r"\b(?:a|the|his|her|their|your|my|our|its|driver's|drivers|driving|learner's|fishing|"
                        r"hunting|liquor|marriage|business|gun|pilot's|software|valid|suspended)\s+(licenses?)\b", re.I)
# gas/petrol: gas is also natural gas, so only where it goes in a car.
PETROL_RX = re.compile(r"\b(?:out of|tank of|gallons? of|fill(?:ed|ing|s)?(?: \w+){0,2}(?: up)? with|cheap|pumped|pumping)\s+(gas)\b|"
                       r"\b(?<!natural )(?<!natural-)(?<!wholesale )(gas)(?=\s+(?:tank|tanks|prices?|pump|pumps|mileage|money|can|cans|gauge|guzzler|guzzlers)\b)", re.I)
CONTEXT = [(TIRE_RX, {"tire": "tyre", "tires": "tyres"}), (LICENCE_RX, {"license": "licence", "licenses": "licences"}),
           (PETROL_RX, {"gas": "petrol"}), (STOREY_RX, {"story": "storey", "stories": "storeys"}),
           (KERB_RX, {"curb": "kerb", "curbs": "kerbs", "curbside": "kerbside", "curbstone": "kerbstone",
                      "curbstones": "kerbstones"})]


def like(au, w):
    """au in w's case: COLOR to COLOUR, Mom to Mum."""
    return au.upper() if len(w) > 1 and w.isupper() else au[0].upper() + au[1:] if w[0].isupper() else au


def in_context(text):
    """tire, license, gas, story and curb, where the words round them settle the sense."""
    for rx, table in CONTEXT:
        def sub(m):
            g = next(i for i in range(1, rx.groups + 1) if m.group(i))
            w = m.group(g)
            if w[0].isupper() and not _starts_sentence(text_now, m.start(g)):
                return m.group(0)  # a name: Driver License Center
            s, e = m.start(g) - m.start(), m.end(g) - m.start()
            return m.group(0)[:s] + like(table[w.lower()], w) + m.group(0)[e:]
        text_now = text
        text = rx.sub(sub, text)
    return text


# Words that look US but are right in Australian English as they are: the verb license, natural
# gas, the verb fall, a short story. Training only on the conversions taught the add-on to swap
# these too (they agreed to licence it), so it also gets keep pairs: an Australian sentence, and
# the same sentence with one such word wrongly swapped, to prefer the sentence as it is.
KEEP = [
    (re.compile(r"\b(?:to|will|would|can|could|may|might|must|should|not|they|we|you|who)\s+(license)\b", re.I),
     {"license": "licence"}),
    (re.compile(r"\b(licensed|licensing)\b", re.I), {"licensed": "licenced", "licensing": "licencing"}),
    (re.compile(r"\b(?:never|rarely|seldom|soon|quickly|easily|he|she|it)\s+(tires)\b|\b(tires)(?=\s+(?:of|easily|quickly)\b)", re.I),
     {"tires": "tyres"}),
    (re.compile(r"\b(?:natural|greenhouse|tear|nerve|noble|inert|toxic|poison|poisonous|methane|hydrogen|helium|"
                r"dioxide|CO2|laughing|shale)\s+(gas)\b|\b(gas)(?=\s+(?:giant|giants|cloud|clouds|molecule|molecules|"
                r"emissions|exchange|turbine|turbines|pipeline|pipelines|field|fields|reserves|bubbles|phase|leak|"
                r"heating|stove|bill|bills|supply|company|industry)\b)", re.I), {"gas": "petrol"}),
    (re.compile(r"\b(?:to|will|would|could|may|might|can|cannot|don't|didn't|not|never|often|they|we|you)\s+(fall)\b|"
                r"\b(fall)(?=\s+(?:asleep|down|over|off|apart|into|in love|behind|short|silent|ill|prey|victim)\b)", re.I),
     {"fall": "autumn"}),
    (re.compile(r"\b(?:short|bedtime|love|news|cover|success|true|ghost|life|back|whole|same|long|funny|sad)\s+(story|stories)\b|"
                r"\b(story|stories)(?=\s+(?:about|is|was|teller|tellers|telling|line|lines|book|books)\b)", re.I),
     {"story": "storey", "stories": "storeys"}),
    (re.compile(r"\b(?:to|will|would|could|can|must|should|help|helps|helped|helping)\s+(curb)\b|\b(curbing|curbed)\b", re.I),
     {"curb": "kerb", "curbing": "kerbing", "curbed": "kerbed"}),
]


def keep_pairs(au):
    """(wrongly swapped, as it is) for each word in an Australian sentence that looks US but is
    right: the KEEP words, and capitalised words mid-sentence that spelling() leaves alone as
    names (Pearl Harbor, Rockefeller Center)."""
    out = []
    for rx, table in KEEP:
        for m in rx.finditer(au):
            g = next(i for i in range(1, rx.groups + 1) if m.group(i))
            w = m.group(g)
            if w[0].isupper() and not _starts_sentence(au, m.start(g)):
                continue
            out.append(("rule", au[:m.start(g)] + like(table[w.lower()], w) + au[m.end(g):], au))
    for m in WORD_RX.finditer(au):
        w = m.group(0)
        if (w[0].isupper() and w[1:].islower() and w.lower() in SINGLE and w.lower() not in ANY_CASE
                and not _starts_sentence(au, m.start())):
            out.append(("name", au[:m.start()] + like(SINGLE[w.lower()], w) + au[m.end():], au))
    return out


def spelling(text):
    """US to Australian English: the words settled by context, VarCon's spellings, then the everyday words."""
    text = in_context(text)
    def swap(m, table):
        w = m.group(0)
        au = table.get(w.lower())
        if au is None:
            return w
        if w.lower() in ANY_CASE and w not in (w.lower(), w.capitalize()):
            return w  # MoM (month over month), MOMS: not mother
        if w[0].isupper() and w.lower() not in ANY_CASE and not _starts_sentence(text_now, m.start()):
            return w
        if len(w) > 1 and w.isupper():
            return au.upper()
        return au[0].upper() + au[1:] if w[0].isupper() else au
    text_now = text
    text = PHRASE_RX.sub(lambda m: swap(m, WORDS), text)
    text_now = text
    return WORD_RX.sub(lambda m: swap(m, SINGLE), text)


# Hand-written pairs, in sentences that aren't in the training text.
HAND = [("The children walked along the {}.", "sidewalk", "footpath"), ("My {} made dinner for us.", "mom", "mum"),
        ("We filled the car with {}.", "gas", "petrol"), ("Put the {} in the bin.", "trash", "rubbish"),
        ("She bought some {} at the shop.", "candy", "lollies"), ("He ate a {} with his tea.", "cookie", "biscuit"),
        ("The family drove to the beach on {}.", "vacation", "holiday"),
        ("Many birds fly south in the {}.", "fall", "autumn"), ("He shone the {} into the cave.", "flashlight", "torch"),
        ("The farmer drove his {} into town.", "pickup truck", "ute"),
        ("The baby needed a clean {}.", "diaper", "nappy"), ("He put on a warm {}.", "sweater", "jumper"),
        ("They parked in the {}.", "parking lot", "car park"), ("She called me on her {}.", "cell phone", "mobile"),
        ("Write your {} on the letter.", "zip code", "postcode"), ("The bird's feathers are a bright {}.", "color", "colour"),
        ("Its fur is {} on the back.", "gray", "grey"), ("The young birds {} in summer.", "molt", "moult"),
        ("They {} long distances to find food.", "traveled", "travelled"), ("The ants {} their nest.", "organize", "organise")]


def held(key, frac=10):
    """Every frac-th item, by a hash of its key, is held out."""
    return zlib.crc32(key.encode()) % frac == 0


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if 20 <= len(s.strip()) <= 300]


def load_animals(path):
    out = []
    for l in open(path):
        a = json.loads(l)
        out.append((a["title"], a["text"]))
    return out


def load_stories(path, n):
    """The first n stories, each (key, US text, Australian text)."""
    out = []
    for t in open(path, encoding="utf-8").read().split("<|endoftext|>"):
        t = t.strip()
        if t:
            out.append((t[:80], t, spelling(t)))
            if len(out) >= n:
                break
    return out


# Documents that already use British or Australian spelling, skipped: FineWeb is mostly US text.
BRITISH = re.compile(r"\b(colour|centre|organis|realis|favourite|behaviour|metre|neighbour|defence|travelled|grey)\w*",
                     re.I)


def load_fineweb(path, n):
    """The first n US documents in a FineWeb parquet file that the conversion changes, each
    (key, US text, Australian text)."""
    import pyarrow.parquet as pq
    f, out = pq.ParquetFile(path), []
    for rg in range(f.metadata.num_row_groups):
        for t in f.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            if BRITISH.search(t):
                continue
            au = spelling(t)
            if au != t:
                out.append((t[:80], t, au))
                if len(out) >= n:
                    return out
    return out


def changed_words(us, au):
    """The Australian words a conversion put in: [favourite], [car, park]."""
    a, b = re.findall(r"[A-Za-z]+", us), re.findall(r"[A-Za-z]+", au)
    return [balance_key(w) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if t != "equal" for w in b[j1:j2]]


def balance_key(w):
    """Mum capitalised (Thanks, Mum) counts apart from mum, or the common lowercase one fills its cap."""
    return w if w in ("Mum", "Mums", "Mummy") else w.lower()


def balance(ps, cap, rnd):
    """Pairs, shuffled, keeping one only while one of its changed words has fewer than cap: the
    common words (favourite, centre, mum) stop at cap and the rare ones keep all they have."""
    ps = ps[:]
    rnd.shuffle(ps)
    seen, out = {}, []
    for a, b in ps:
        ws = set(changed_words(a, b))
        if any(seen.get(w, 0) < cap for w in ws):
            out.append((a, b))
            for w in ws:
                seen[w] = seen.get(w, 0) + 1
    return out


def stream(tok, texts, eos):
    ids = []
    for t in texts:
        ids += tok.encode(t, add_special_tokens=False).ids + [eos]
    return ids


def sentence_lp(net, tok, s, bos):
    ids = torch.tensor([[bos] + tok.encode(s, add_special_tokens=False).ids], device=DEV)
    lg = net.forward(ids[:, :-1]).float().log_softmax(-1)
    return lg[0].gather(1, ids[0, 1:, None]).sum().item(), ids.shape[1] - 1


@torch.no_grad()
def score(net, tok, pairs, same, wiki, bos, tag):
    res = {}
    for name, ps in pairs.items():
        au = sum(sentence_lp(net, tok, b, bos)[0] > sentence_lp(net, tok, a, bos)[0] for a, b in ps)
        res[name] = au / max(1, len(ps))
    tot, n = 0.0, 0
    for s in same:
        lp, k = sentence_lp(net, tok, s, bos)
        tot, n = tot - lp, n + k
    res["unchanged loss"] = tot / n
    tot, n = 0.0, 0
    for s in wiki:
        lp, k = sentence_lp(net, tok, s, bos)
        tot, n = tot - lp, n + k
    res["wiki loss"] = tot / n
    print(f"{tag}: AU preferred " + ", ".join(f"{k} {v:.0%} ({len(pairs[k])})" for k, v in res.items() if k in pairs) +
          f"; loss on unchanged sentences {res['unchanged loss']:.3f}, on wiki.txt {res['wiki loss']:.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--animals", default="artifacts/animals_all/articles.jsonl")
    ap.add_argument("--stories", default=None, help="TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--n-stories", type=int, default=30000)
    ap.add_argument("--fineweb", default=None, help="a FineWeb sample parquet file (sample/10BT/000_00000.parquet)")
    ap.add_argument("--mum", default=None,
                    help="TinyStoriesV2-GPT4-valid.txt: its sentences speaking to Mom (Thanks, Mom), which "
                         "FineWeb hardly has, up to --per-word of them")
    ap.add_argument("--keep-pairs", type=int, default=2,
                    help="keep pairs (see KEEP) in each batch of 16; 0 for none")
    ap.add_argument("--name-share", type=float, default=0.2, help="names' share of the keep pairs")
    ap.add_argument("--n-fineweb", type=int, default=40000, help="US documents the conversion changes")
    ap.add_argument("--per-word", type=int, default=200,
                    help="training pairs a changed word can be in, so the common ones don't swamp the rest")
    ap.add_argument("--wiki", default="artifacts/tinymoe/wiki.txt")
    ap.add_argument("--base", default="hf_dense_w1_10k")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0,
                    help="0: one pass over the changed sentences (with --plain, give a number)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128, help="with --plain: tokens a row")
    ap.add_argument("--plain", action="store_true", help="train on the running text, not the changed words")
    ap.add_argument("--loss", choices=["pairs", "focused"], default="pairs")
    ap.add_argument("--pad", type=int, default=96,
                    help="sentences are padded to this many tokens, and longer ones dropped: one shape "
                         "a step keeps the Mac's GPU memory from growing")
    ap.add_argument("--beta", type=float, default=1.0, help="with --loss pairs: how sharply the margin counts")
    ap.add_argument("--keep", type=float, default=None,
                    help="weight of staying close to the base model (default 3 with pairs, 1 with focused)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    if args.keep is None:
        args.keep = 3.0 if args.loss == "pairs" else 1.0
    torch.manual_seed(0)
    rnd = random.Random(0)

    animals = [(k, t, spelling(t)) for k, t in load_animals(args.animals)]
    sources = {"animals": animals}
    if args.stories:
        sources["stories"] = load_stories(args.stories, args.n_stories)
    if args.fineweb:
        sources["fineweb"] = load_fineweb(args.fineweb, args.n_fineweb)
    names = list(sources)
    pairs, same, train, tpairs, tsame = {}, [], {}, {}, []
    kps, hkps = {"rule": [], "name": []}, {"rule": [], "name": []}   # keep pairs, training and held out
    for name, docs in sources.items():
        train[name] = [au for k, us, au in docs if not held(k)]
        ps, tps = [], []
        for k, us, au in docs:
            if not held(k):
                for a, b in ((x, spelling(x)) for x in sentences(us)):
                    for kind, bad, good in keep_pairs(b):
                        kps[kind].append((bad, good))
                    if a != b:
                        tps.append((a, b))
                    elif len(tsame) < 50000 and rnd.random() < 0.1:
                        tsame.append(a)
                continue
            for a, b in ((x, spelling(x)) for x in sentences(us)):
                for kind, bad, good in keep_pairs(b):
                    hkps[kind].append((bad, good))
                if a != b:
                    ps.append((a, b))
                elif len(same) < 10000:
                    same.append(a)
        rnd.shuffle(ps)
        pairs[name] = ps[:args.n_eval]
        if args.mum and name == names[-1]:
            mum = [(a, spelling(a)) for t in open(args.mum, encoding="utf-8").read().split("<|endoftext|>")
                   for a in sentences(t.strip()) if re.search(r",\s*Mom(my)?\b|\bMom(my)?\s*[,!?]", a)]
            rnd.shuffle(mum)
            tps += mum[:args.per_word]
            print(f"{min(len(mum), args.per_word):,} sentences speaking to Mom, from {args.mum}", flush=True)
        tpairs[name] = balance(tps, args.per_word, rnd)
        print(f"{name}: {len(tps):,} changed training sentences, {len(tpairs[name]):,} after capping each "
              f"word at {args.per_word}", flush=True)
    pairs["hand"] = [(s.format(a), s.format(b)) for s, a, b in HAND]
    if args.keep_pairs:
        # Names are many (every Center, Labor, Harbor) and all keep a US spelling: at three-quarters of
        # the keep pairs they taught -ize is right in general (realize, organization), so they're held
        # to --name-share of them.
        rule = balance(kps["rule"], args.per_word, rnd)
        name = balance(kps["name"], args.per_word // 4, rnd)
        tpairs["keep"] = rule + name[:int(len(rule) * args.name_share / (1 - args.name_share))]
        hk = balance(hkps["rule"], 40, rnd)[:2 * args.n_eval // 3]
        pairs["keep"] = hk + balance(hkps["name"], 10, rnd)[:args.n_eval - len(hk)]
        print(f"keep pairs: {len(kps['rule']):,} rule and {len(kps['name']):,} name, {len(tpairs['keep']):,} after "
              f"capping; {len(pairs['keep'])} held out", flush=True)
        for a, b in tpairs["keep"][:3]:
            print(f"  wrong: {a}\n  right: {b}")
    rnd.shuffle(same)
    same = same[:args.n_eval]
    wiki = [s for s in sentences(open(args.wiki, encoding="utf-8").read()) if spelling(s) == s]
    random.Random(1).shuffle(wiki)  # its own seed, so every run is scored on the same wiki sentences
    wiki = wiki[:args.n_eval]
    print(", ".join(f"{n} {len(d)} documents ({sum(us != au for k, us, au in d)} changed)" for n, d in sources.items()) +
          "; held-out pairs: " + ", ".join(f"{k} {len(v)}" for k, v in pairs.items()), flush=True)
    for a, b in pairs[names[-1]][:4] + pairs["animals"][:2]:
        print(f"  US: {a}\n  AU: {b}")

    cfg = json.load(open(f"{args.art}/{args.base}/config.json"))
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{args.art}/{args.base}/model.safetensors").items()}
    tok = Tokenizer.from_file(f"{args.art}/{args.base}/tokenizer.json")
    tok.no_truncation()
    bos, eos = cfg.get("bos_token_id", 1), cfg.get("eos_token_id", 2)
    if args.plain:
        ids = {n: stream(tok, t, eos) for n, t in train.items()}
        print("training tokens: " + ", ".join(f"{n} {len(v):,}" for n, v in ids.items()), flush=True)
    else:
        def enc(sentence):
            return [bos] + tok.encode(sentence, add_special_tokens=False).ids

        def pair_row(us, au):
            """The Australian ids and which of them differ from the US version, then the same
            for the US ids. The token after each change counts as differing too: after "petrol" the
            base model doesn't expect "station", and holding it to the base would keep it that way."""
            a, b = enc(us), enc(au)
            ca, cb = [False] * len(a), [False] * len(b)
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag != "equal":
                    for i in range(i1, i2):
                        ca[i] = True
                    for j in range(j1, j2):
                        cb[j] = True
                    if i2 < len(a) and j2 < len(b):
                        ca[i2] = cb[j2] = True
            return b, cb, a, ca
        fits = lambda r: len(r[0]) <= args.pad and (r[2] is None or len(r[2]) <= args.pad)
        rows = {n: [r for r in (pair_row(a, b) for a, b in ps) if fits(r)] for n, ps in tpairs.items()}
        keep_rows = [r for r in ((e, [False] * len(e), None, None) for e in map(enc, tsame)) if fits(r)]
        print("training sentences: " + ", ".join(f"{n} {len(v):,} changed" for n, v in rows.items()) +
              f", {len(keep_rows):,} unchanged", flush=True)
        # The changed sentences of every source in one pool, walked in a shuffled order: taking the
        # sources in turn gave the 756 animal sentences twice the slots of 229,000 FineWeb ones, so
        # the animals were memorised and most of FineWeb never seen.
        pool = [r for n in names for r in rows[n]]

        def walk(xs):
            while True:
                rnd.shuffle(xs)
                yield from xs
        changed = walk(pool)
        n_changed = args.batch - args.batch // 4
        if args.steps == 0:
            args.steps = math.ceil(len(pool) / n_changed)
        print(f"{args.steps:,} steps: each changed sentence seen {args.steps * n_changed / len(pool):.1f} times", flush=True)
        base = DenseNet(W, cfg, board=True)

    A, B = make_lora(W, cfg, args.rank)
    scale = 2.0
    net = LoraNet(W, cfg, A, B, scale)
    hist = [{"step": 0, **score(net, tok, pairs, same, wiki, bos, "before training")}]

    params = list(A.values()) + list(B.values())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    T = args.seq + 1
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        if args.plain:
            batch_rows = []
            for i in range(args.batch):          # the sources in turn
                s = ids[names[i % len(names)]]
                o = rnd.randrange(len(s) - T)
                batch_rows.append([bos] + s[o:o + T - 1])
            x = torch.tensor(batch_rows, device=DEV)
            lg = net.forward(x[:, :-1])
            loss = F.cross_entropy(lg.transpose(1, 2), x[:, 1:])
        if not args.plain:
            # A quarter unchanged sentences, --keep-pairs keep pairs in their place; the rest changed
            # ones, from the pool.
            nk = args.keep_pairs if "keep" in rows else 0
            got = [rnd.choice(rows["keep"]) if i % 4 == 3 and i // 4 >= args.batch // 4 - nk else
                   rnd.choice(keep_rows) if i % 4 == 3 else next(changed)
                   for i in range(args.batch)]
        if not args.plain and args.loss == "pairs":
            # Both forms of each changed sentence: Australian rows first, then the US ones.
            pr = [g for g in got if g[2] is not None]
            seqs = [(g[0], g[1]) for g in got] + [(g[2], g[3]) for g in pr]
            seqs += [([], [])] * (2 * len(got) - len(seqs))      # empty rows, so every step has one shape
            L = args.pad
            x = torch.tensor([q + [eos] * (L - len(q)) for q, c in seqs], device=DEV)
            real = torch.tensor([[1.0] * len(q) + [0.0] * (L - len(q)) for q, c in seqs], device=DEV)[:, 1:]
            ch = torch.tensor([c + [False] * (L - len(c)) for q, c in seqs], device=DEV)[:, 1:].float()
            lp = net.forward(x[:, :-1]).float().log_softmax(-1)
            with torch.no_grad():
                blp = base.forward(x[:, :-1]).float().log_softmax(-1)
            tgt = x[:, 1:, None]
            span = (lp.gather(2, tgt)[..., 0] * ch).sum(1)          # log-prob of each row's differing tokens
            au_i = torch.tensor([i for i, g in enumerate(got) if g[2] is not None], device=DEV)
            us_i = torch.arange(len(got), len(got) + len(pr), device=DEV)
            margin = span[au_i] - span[us_i]
            learn = -F.logsigmoid(args.beta * margin).mean()
            kl = (blp.exp() * (blp - lp)).sum(-1)
            stay = (kl * real * (1 - ch)).sum() / (real * (1 - ch)).sum()
            loss = learn + args.keep * stay
        elif not args.plain:
            L = max(len(r[0]) for r in got)
            x = torch.tensor([r[0] + [eos] * (L - len(r[0])) for r in got], device=DEV)
            real = torch.tensor([[1.0] * len(r[0]) + [0.0] * (L - len(r[0])) for r in got], device=DEV)[:, 1:]
            ch = torch.tensor([r[1] + [False] * (L - len(r[1])) for r in got], device=DEV)[:, 1:].float()
            lg = net.forward(x[:, :-1]).float()
            with torch.no_grad():
                blp = base.forward(x[:, :-1]).float().log_softmax(-1)
            lp = lg.log_softmax(-1)
            ce = F.nll_loss(lp.transpose(1, 2), x[:, 1:], reduction="none")
            kl = (blp.exp() * (blp - lp)).sum(-1)
            learn = (ce * ch).sum() / ch.sum().clamp_min(1)
            stay = (kl * real * (1 - ch)).sum() / (real * (1 - ch)).sum()
            loss = learn + args.keep * stay
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0:
            extra = "" if args.plain else f" ({'pair margin loss' if args.loss == 'pairs' else 'changed words'} {learn.item():.3f}, drift {stay.item():.4f})"
            print(f"step {step}: loss {loss.item():.4f}{extra}, lr {lr:.1e}, {(time.time() - t0) / step:.2f} s a step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            hist.append({"step": step, **score(net, tok, pairs, same, wiki, bos, f"step {step}")})

    with torch.no_grad():
        r8 = LoraNet(W, cfg, {k: round_rows(v, 8) for k, v in A.items()},
                     {k: round_rows(v, 8) for k, v in B.items()}, scale)
        hist.append({"step": args.steps, "bits": 8, **score(r8, tok, pairs, same, wiki, bos, "8-bit add-on")})
    os.makedirs(args.runs, exist_ok=True)
    json.dump(hist, open(f"{args.runs}/dialect-au-r{args.rank}-{'plain' if args.plain else args.loss}"
                          f"{'-' + '-'.join(names[1:]) if len(names) > 1 else ''}.json", "w"), indent=1)
    if args.out:
        out = f"{args.art}/{args.out}"
        os.makedirs(out, exist_ok=True)
        save_safetensors(f"{out}/lora.safetensors", {**{k + ".lora_A": v.detach() for k, v in A.items()},
                                                    **{k + ".lora_B": v.detach() for k, v in B.items()}})
        json.dump({"base": args.base, "rank": args.rank, "scale": scale,
                   "targets": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                               "block_sparse_moe.experts.0.w1", "block_sparse_moe.experts.0.w3",
                               "block_sparse_moe.experts.0.w2"]},
                  open(f"{out}/lora.json", "w"), indent=1)
        print(f"LoRA in {out}/", flush=True)


if __name__ == "__main__":
    main()
