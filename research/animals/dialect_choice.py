"""Word choices for an Australian English add-on: each prompt ends just before a word with a US and
an Australian form, and the add-on should find the Australian form more likely.

    python -I research/animals/dialect_choice.py artifacts/tinymoe lora_au_r8 [lora_au_r16 ...]

The prompts are written for this test, not taken from the training text or from dialect.py's rules,
and some groups go past what the training covers:
- spelling: -our, -re, -ise and -yse, doubled l, ae and oe, and other VarCon spellings;
- words: everyday words dialect.py swaps (cookie, trash, sweater, mom, store);
- context: tyre, licence and petrol, which dialect.py swaps only where the sense is clear;
- untrained: Australian words no rule teaches (doona, esky, thongs), to see if any carry over;
- keep: places where the US-looking form is right in Australia too (to license, natural gas,
  Pearl Harbor, the Labor party): the add-on should not swap these, so here the first form is right.
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "tinymoe")]
from dense import DenseNet  # noqa: E402
from finetune import DEV  # noqa: E402
from lora import LoraNet, round_rows  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

# (prompt, US form, Australian form); in "keep", (prompt, right form, wrong form).
TESTS = {
    "spelling": [
        ("The paint comes in more than one", " color", " colour"),
        ("Autumn leaves change", " color", " colour"),
        ("The photos were printed in full", " color", " colour"),
        ("The flag's", " colors", " colours"),
        ("The market was busy and", " colorful", " colourful"),
        ("Could you do me a", " favor", " favour"),
        ("The referee ruled in their", " favor", " favour"),
        ("Pizza is my", " favorite", " favourite"),
        ("Which song is your", " favorite", " favourite"),
        ("It is a great", " honor", " honour"),
        ("The singer was", " honored", " honoured"),
        ("He was buried with full military", " honors", " honours"),
        ("She has a dry sense of", " humor", " humour"),
        ("The workers were paid for their", " labor", " labour"),
        ("We borrowed a ladder from our", " neighbor", " neighbour"),
        ("The noise annoyed the", " neighbors", " neighbours"),
        ("Scientists studied the birds'", " behavior", " behaviour"),
        ("The teacher was unhappy with her rude", " behavior", " behaviour"),
        ("The soup had a strong", " flavor", " flavour"),
        ("Boats were tied up in the", " harbor", " harbour"),
        ("She heard a", " rumor", " rumour"),
        ("The kettle gave off water", " vapor", " vapour"),
        ("The fridge had a strange", " odor", " odour"),
        ("The knight wore a suit of", " armor", " armour"),
        ("It was a difficult", " endeavor", " endeavour"),
        ("The old man was still full of", " vigor", " vigour"),
        ("She works in a beauty", " parlor", " parlour"),
        ("The museum is in the", " center", " centre"),
        ("She stood in the", " center", " centre"),
        ("The town's community", " center", " centre"),
        ("There are two call", " centers", " centres"),
        ("The race was ten", " kilometers", " kilometres"),
        ("The wall is two", " meters", " metres"),
        ("He won the 100", " meters", " metres"),
        ("The insect was one", " centimeter", " centimetre"),
        ("We saw a play at the", " theater", " theatre"),
        ("The town has two", " theaters", " theatres"),
        ("Add two", " liters", " litres"),
        ("The bottle holds one", " liter", " litre"),
        ("Bread is high in", " fiber", " fibre"),
        ("The building has three", " stories", " storeys"),
        ("He tripped on the", " curb", " kerb"),
        ("We need to", " organize", " organise"),
        ("The meeting was well", " organized", " organised"),
        ("She works for a charity", " organization", " organisation"),
        ("I", " realize", " realise"),
        ("He finally", " realized", " realised"),
        ("She came to the", " realization", " realisation"),
        ("Please don't", " apologize", " apologise"),
        ("He", " apologized", " apologised"),
        ("You should", " recognize", " recognise"),
        ("I didn't", " recognize", " recognise"),
        ("The critics", " criticized", " criticised"),
        ("We need to", " prioritize", " prioritise"),
        ("The old factory was", " modernized", " modernised"),
        ("Some doctors", " specialize", " specialise"),
        ("We need to", " analyze", " analyse"),
        ("The lab results were", " analyzed", " analysed"),
        ("Let me", " summarize", " summarise"),
        ("Try to", " memorize", " memorise"),
        ("I want to", " emphasize", " emphasise"),
        ("The accident left him", " paralyzed", " paralysed"),
        ("Rome was an ancient", " civilization", " civilisation"),
        ("The deal was", " finalized", " finalised"),
        ("The payment was", " authorized", " authorised"),
        ("She", " traveled", " travelled"),
        ("We are", " traveling", " travelling"),
        ("The weary", " traveler", " traveller"),
        ("The game was", " canceled", " cancelled"),
        ("The flight was", " canceled", " cancelled"),
        ("Every box was", " labeled", " labelled"),
        ("The driver", " signaled", " signalled"),
        ("The builders", " leveled", " levelled"),
        ("They", " marveled", " marvelled"),
        ("Her grandmother's", " jewelry", " jewellery"),
        ("The school", " counselor", " counsellor"),
        ("I will", " enroll", " enrol"),
        ("You must", " fulfill", " fulfil"),
        ("He was a", " skillful", " skilful"),
        ("The first", " installment", " instalment"),
        ("The baby was seen by a", " pediatrician", " paediatrician"),
        ("He was treated for", " anemia", " anaemia"),
        ("The patient needed an", " anesthetic", " anaesthetic"),
        ("The body makes", " estrogen", " oestrogen"),
        ("The team has the best", " defense", " defence"),
        ("It is a criminal", " offense", " offence"),
        ("The kids put on their", " pajamas", " pyjamas"),
        ("The farmer used a", " plow", " plough"),
        ("The cabin was warm and", " cozy", " cosy"),
        ("He grew a", " mustache", " moustache"),
        ("Her hair turned", " gray", " grey"),
        ("The clouds were dark", " gray", " grey"),
        ("The window frames are", " aluminum", " aluminium"),
        ("The children watched the", " airplane", " aeroplane"),
        ("Scientists were", " skeptical", " sceptical"),
        ("The bread was covered in", " mold", " mould"),
        ("The pilot made a sharp", " maneuver", " manoeuvre"),
        ("The country has an", " aging", " ageing"),
        ("Order from our", " catalog", " catalogue"),
        ("He wrote a long", " dialog", " dialogue"),
    ],
    "words": [
        ("After school we ate some", " candy", " lollies"),
        ("Would you like a", " cookie", " biscuit"),
        ("She baked chocolate chip", " cookies", " biscuits"),
        ("Take out the", " trash", " rubbish"),
        ("We went on", " vacation", " holiday"),
        ("They are away on", " vacation", " holiday"),
        ("He turned on his", " flashlight", " torch"),
        ("The baby needs a clean", " diaper", " nappy"),
        ("It's cold, so put on a", " sweater", " jumper"),
        ("We left the car in the", " parking lot", " car park"),
        ("Call me on my", " cell phone", " mobile phone"),
        ("Write your", " zip code", " postcode"),
        ("She pushed the baby in a", " stroller", " pram"),
        ("The baby sucked on a", " pacifier", " dummy"),
        ("On hot days we eat", " popsicles", " icy poles"),
        ("Turn off the", " faucet", " tap"),
        ("There's a letter in the", " mailbox", " letterbox"),
        ("The letters were delivered by the", " mailman", " postman"),
        ("Excuse me, where is the", " restroom", " toilet"),
        ("We bought food at the", " grocery store", " supermarket"),
        ("I'll ask my", " mom", " mum"),
        ("Thanks for dinner,", " Mom", " Mum"),
        ("She is studying", " math", " maths"),
        ("He is good at", " math", " maths"),
        ("The kids walked home along the", " sidewalk", " footpath"),
        ("The leaves turn red in", " the fall", " autumn"),
        ("We moved house last", " fall", " autumn"),
        ("The farmer drove a", " pickup truck", " ute"),
        ("He bought a new", " pickup truck", " ute"),
        ("I'm going to the", " store", " shops"),
        ("Put it in the", " trash can", " rubbish bin"),
        ("We stopped at the", " gas station", " petrol station"),
    ],
    "context": [
        ("My bike has two flat", " tires", " tyres"),
        ("The car needs new", " tires", " tyres"),
        ("He changed the flat", " tire", " tyre"),
        ("Keep a spare", " tire", " tyre"),
        ("Show me your driver's", " license", " licence"),
        ("He lost his", " license", " licence"),
        ("You need a fishing", " license", " licence"),
        ("The software", " license", " licence"),
        ("We ran out of", " gas", " petrol"),
        ("The car's", " gas tank", " petrol tank"),
        ("Fill it up with", " gas", " petrol"),
        ("The price of", " gas", " petrol"),
    ],
    "untrained": [
        ("At the fair we ate", " cotton candy", " fairy floss"),
        ("At the beach she wore", " flip-flops", " thongs"),
        ("It was cold so I pulled up the", " comforter", " doona"),
        ("Put the drinks in the", " cooler", " esky"),
        ("Slice a red", " bell pepper", " capsicum"),
        ("For breakfast we had", " cantaloupe", " rockmelon"),
        ("The town was threatened by a", " wildfire", " bushfire"),
        ("He works as a", " realtor", " real estate agent"),
    ],
    "keep": [
        ("The long walk", " tires", " tyres"),
        ("He never", " tires", " tyres"),
        ("They agreed to", " license", " licence"),
        ("The bar is", " licensed", " licenced"),
        ("The stove runs on natural", " gas", " petrol"),
        ("Carbon dioxide is a", " gas", " petrol"),
        ("Read the electricity", " meter", " metre"),
        ("The doctor's", " practice", " practise"),
        ("She wrote a computer", " program", " programme"),
        ("He told a short", " story", " storey"),
        ("Be careful not to", " fall", " autumn"),
        ("Prices will", " fall", " autumn"),
        ("He voted for the Australian", " Labor", " Labour"),
        ("The attack on Pearl", " Harbor", " Harbour"),
        ("The World Health", " Organization", " Organisation"),
        ("New York's Rockefeller", " Center", " Centre"),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("loras", nargs="*")
    ap.add_argument("--base", default="hf_dense_w1_10k")
    ap.add_argument("--bits", type=int, default=8, help="round the add-on as the board stores it; 0 for none")
    ap.add_argument("--json", default=None, help="write the per-word margins here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every word, not just the misses")
    args = ap.parse_args()

    m = f"{args.art}/{args.base}"
    cfg = json.load(open(f"{m}/config.json"))
    w = {k: v.to(DEV).float() for k, v in load_safetensors(f"{m}/model.safetensors").items()}
    tok = Tokenizer.from_file(f"{m}/tokenizer.json")
    nets = {"off": DenseNet(w, cfg, board=True)}
    for name in args.loras:
        meta = json.load(open(f"{args.art}/{name}/lora.json"))
        lw = load_safetensors(f"{args.art}/{name}/lora.safetensors")
        rnd = (lambda t: round_rows(t, args.bits)) if args.bits else (lambda t: t)
        a = {k[:-7]: rnd(v.to(DEV).float()) for k, v in lw.items() if k.endswith(".lora_A")}
        b = {k[:-7]: rnd(v.to(DEV).float()) for k, v in lw.items() if k.endswith(".lora_B")}
        nets[name] = LoraNet(w, cfg, a, b, meta["scale"])
    bos = 1

    @torch.no_grad()
    def lp(net, prompt, word):
        p = tok.encode(prompt, add_special_tokens=False).ids
        full = tok.encode(prompt + word, add_special_tokens=False).ids
        assert full[:len(p)] == p, f"the word changes how the prompt splits: {prompt!r} {word!r}"
        ids = torch.tensor([[bos] + full], device=DEV)
        lg = torch.log_softmax(net.forward(ids[:, :-1])[0].float(), -1)
        return sum(float(lg[len(p) + i, t]) for i, t in enumerate(full[len(p):]))

    out = {}
    for name, net in nets.items():
        # Each form is scored with the full stop after it, so the end of the word counts too: without it
        # "math" is a prefix of "maths" and wins whenever the model would go on to "s" at all.
        out[name] = {g: [lp(net, pr, b + ".") - lp(net, pr, a + ".") for pr, a, b in ts] for g, ts in TESTS.items()}
    for g, ts in TESTS.items():
        print(f"== {g} ({len(ts)})" + ("  margin is wrong form minus right form" if g == "keep" else ""))
        for i, (pr, a, b) in enumerate(ts):
            ds = [out[n][g][i] for n in nets]
            good = [(d < 0) if g == "keep" else (d > 0) for d in ds]
            if args.verbose or not all(good[1:]):  # a miss by any add-on
                print(f"  {pr + ' ___':42} {a.strip():14}/{b.strip():18} " +
                      "  ".join(f"{d:+6.2f}{'' if ok else '*'}" for d, ok in zip(ds, good)))
    print("\n" + f"{'':22}" + "".join(f"{g:>12}" for g in TESTS) + f"{'all but keep':>14}")
    for name in nets:
        row, right, total = [], 0, 0
        for g, ts in TESTS.items():
            n = sum((d < 0) if g == "keep" else (d > 0) for d in out[name][g])
            row.append(f"{n}/{len(ts)}")
            if g != "keep":
                right, total = right + n, total + len(ts)
        print(f"{name[:22]:22}" + "".join(f"{r:>12}" for r in row) + f"{f'{right}/{total} {right / total:.0%}':>14}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
