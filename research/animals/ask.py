"""Ask your own questions about an animal, answered from its passage by the LoRA and by the
fully fine-tuned model side by side (copy-only, as on the board).

    python -I research/animals/ask.py artifacts/tinymoe --data artifacts/animals_more \
        --lora lora_qa_r8 --full hf_qa_w1_more Starling "What do starlings eat?" ...

With no questions it asks the passage's own test questions. Each of the animal's passages is
tried in turn, so a question can find the passage that holds its answer: the answer shown is
the one from the passage the model is most sure of.
"""
import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from finetune import DEV  # noqa: E402
from dense import DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from qa import NEWLINE, encode  # noqa: E402
from lora import LoraNet  # noqa: E402


@torch.no_grad()
def answer(net, tok, ex, limit=16):
    """Copy-only greedy answer, as qa.answer, and its mean log-probability per token."""
    ids, a = encode(tok, ex, True)
    ids = ids[:a]
    src = tok.encode(f"{ex['title']}: {ex['passage']}", add_special_tokens=False).ids
    live, lp = None, []
    for _ in range(limit):
        lg = net.forward(torch.tensor([ids], device=DEV))[0, -1].log_softmax(-1)
        nexts = set(src) if live is None else {src[i + 1] for i in live if i + 1 < len(src)}
        allowed = torch.full_like(lg, float("-inf"))
        allowed[list(nexts | ({NEWLINE} if live is not None else set()))] = 0
        nxt = (lg + allowed).argmax().item()
        lp.append(lg[nxt].item())
        if nxt == NEWLINE:
            break
        live = [i for i in (range(len(src)) if live is None else [j + 1 for j in live])
                if i < len(src) and src[i] == nxt]
        ids.append(nxt)
    return tok.decode(ids[a:]).strip(), sum(lp) / len(lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("animal")
    ap.add_argument("questions", nargs="*")
    ap.add_argument("--data", default="artifacts/animals_more")
    ap.add_argument("--lora", default="lora_qa_r8")
    ap.add_argument("--full", default="hf_qa_w1_more")
    args = ap.parse_args()

    meta = json.load(open(f"{args.art}/{args.lora}/lora.json"))
    base = f"{args.art}/{meta['base']}"
    cfg = json.load(open(f"{base}/config.json"))
    tok = Tokenizer.from_file(f"{base}/tokenizer.json")
    tok.no_truncation()
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{base}/model.safetensors").items()}
    L = {k: v.to(DEV).float() for k, v in load_safetensors(f"{args.art}/{args.lora}/lora.safetensors").items()}
    A = {k[:-7]: v for k, v in L.items() if k.endswith(".lora_A")}
    B = {k[:-7]: v for k, v in L.items() if k.endswith(".lora_B")}
    lora = LoraNet(W, cfg, A, B, meta["scale"])
    F = {k: v.to(DEV).float() for k, v in load_safetensors(f"{args.art}/{args.full}/model.safetensors").items()}
    full = DenseNet(F, cfg, board=True)

    qa = [json.loads(l) for l in open(f"{args.data}/qa.jsonl")]
    mine = [e for e in qa if e["title"].lower() == args.animal.lower()]
    if not mine:
        sys.exit(f"no passages for {args.animal!r}")
    passages = list(dict.fromkeys(e["passage"] for e in mine))
    split = mine[0]["split"]
    print(f"{mine[0]['title']}: {len(passages)} passages, {'held out' if split == 'test' else 'trained on'}")
    asks = [(q, None) for q in args.questions] or [(e["question"], e["answer"]) for e in mine if e["split"] == "test"]
    for q, want in asks:
        best = {}
        for p in passages:
            ex = {"title": mine[0]["title"], "passage": p, "question": q, "answer": ""}
            for name, net in (("LoRA", lora), ("full", full)):
                got = answer(net, tok, ex)
                if name not in best or got[1] > best[name][1]:
                    best[name] = got
        print(f"\n{q}" + (f"  (want: {want})" if want else ""))
        for name in ("LoRA", "full"):
            print(f"  {name:5s} {best[name][0]}")


if __name__ == "__main__":
    main()
