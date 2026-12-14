"""Teach the animal question skill as a LoRA instead of a full fine-tune: the one-expert dense
model's weights stay as they are, and each layer's seven matrices (q, k, v, o and the three
feed-forward ones) get an add-on B @ A of rank r. Trains through the board's rounding: the base
weights are rounded as the board stores them, the add-on is kept in full precision (on the
board it would be a separate small matrix multiply, so it doesn't need the base's 3 or 4 bits).

    python -I research/animals/lora.py artifacts/tinymoe --data artifacts/animals_more \
        --base hf_dense_w1_10k --rank 8 --out lora_qa_r8 [--steps 4000]

Then scores copy-only answers on the held-out animals (exact and F1, as baseline.py scores
them) and writes the LoRA to artifacts/tinymoe/OUT/lora.safetensors.

    python -I research/animals/lora.py artifacts/tinymoe --data artifacts/animals_more \
        --score-full hf_qa_w1_more

scores a fully fine-tuned model the same way, to compare against, and

    python -I research/animals/lora.py artifacts/tinymoe --score-lora lora_qa_r8 --lora-bits 8

scores a saved LoRA with its A and B rounded as the board would keep them: signed integers of
that many bits, one scale for each row.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from finetune import DEV, save_safetensors  # noqa: E402
from dense import DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from qa import answer, batch, report  # noqa: E402
from baseline import f1, norm  # noqa: E402

TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "block_sparse_moe.experts.0.w1", "block_sparse_moe.experts.0.w3", "block_sparse_moe.experts.0.w2")


class LoraNet(DenseNet):
    """DenseNet with W[name] (rounded as on the board) + scale * B[name] @ A[name]."""

    def __init__(self, W, cfg, A, B, scale):
        super().__init__(W, cfg, board=True)
        self.A, self.B, self.scale = A, B, scale
        self.base = {}

    def w(self, name, bits=4):
        if name not in self.base:                   # the base never changes: round it once
            with torch.no_grad():
                self.base[name] = super().w(name, bits)
        v = self.base[name]
        if name in self.A:
            v = v + self.scale * (self.B[name] @ self.A[name])
        return v


def make_lora(W, cfg, rank, seed=0):
    """A small and random, B zero, so training starts from the base model exactly."""
    g = torch.Generator().manual_seed(seed)
    A, B = {}, {}
    for l in range(cfg["num_hidden_layers"]):
        for t in TARGETS:
            name = f"model.layers.{l}.{t}.weight"
            out, inp = W[name].shape
            A[name] = (torch.randn(rank, inp, generator=g) / math.sqrt(inp)).to(DEV).requires_grad_()
            B[name] = torch.zeros(out, rank, device=DEV, requires_grad=True)
    return A, B


def round_rows(m, bits):
    """m with each row rounded to signed bits-bit steps of its own scale (largest value / top
    code), as the board would store it."""
    top = 2 ** (bits - 1) - 1
    scale = m.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / top
    return (m / scale).round().clamp(-top, top) * scale


@torch.no_grad()
def copy_scores(net, tok, test, tag):
    rows, ex, f = [], 0, 0.0
    t0 = time.time()
    for e in test:
        got = answer(net, tok, e, copy=True)
        rows.append({"title": e["title"], "question": e["question"], "want": e["answer"], "got": got})
        ex += norm(got) == norm(e["answer"])
        f += f1(got, e["answer"])
    print(f"{tag}: copy-only on {len(test)} held-out questions, exact {ex / len(test):.1%}, "
          f"F1 {f / len(test):.1%} ({time.time() - t0:.0f} s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--data", default="artifacts/animals_more")
    ap.add_argument("--base", default="hf_dense_w1_10k")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=None, help="scale is alpha / rank (default 2 x rank)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--score-full", default=None, help="score this fully fine-tuned model and stop")
    ap.add_argument("--score-lora", default=None, help="score this saved LoRA and stop")
    ap.add_argument("--lora-bits", type=int, default=8, help="with --score-lora: round A and B to this (0: don't)")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    torch.manual_seed(0)

    qa = [json.loads(l) for l in open(f"{args.data}/qa.jsonl")]
    train = [e for e in qa if e["split"] == "train"]
    test = [e for e in qa if e["split"] == "test"]
    print(f"{len(train)} training questions, {len(test)} on {len({e['title'] for e in test})} held-out animals")

    if args.score_lora:
        meta = json.load(open(f"{args.art}/{args.score_lora}/lora.json"))
        args.base = meta["base"]
    name = args.score_full or args.base
    cfg = json.load(open(f"{args.art}/{name}/config.json"))
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{args.art}/{name}/model.safetensors").items()}
    tok = Tokenizer.from_file(f"{args.art}/{name}/tokenizer.json")
    tok.no_truncation()

    if args.score_full:
        net = DenseNet(W, cfg, board=True)
        report(args.score_full, net, tok, test)
        rows = copy_scores(net, tok, test, args.score_full)
        json.dump(rows, open(f"{args.runs}/animals-lora-full-{args.score_full}.json", "w"), indent=1)
        return

    if args.score_lora:
        L = load_safetensors(f"{args.art}/{args.score_lora}/lora.safetensors")
        A = {k[:-7]: v.to(DEV).float() for k, v in L.items() if k.endswith(".lora_A")}
        B = {k[:-7]: v.to(DEV).float() for k, v in L.items() if k.endswith(".lora_B")}
        if args.lora_bits:
            A = {k: round_rows(v, args.lora_bits) for k, v in A.items()}
            B = {k: round_rows(v, args.lora_bits) for k, v in B.items()}
        net = LoraNet(W, cfg, A, B, meta["scale"])
        bits = f"{args.lora_bits}-bit" if args.lora_bits else "unrounded"
        rows = copy_scores(net, tok, test, f"{args.score_lora}, {bits}")
        json.dump(rows, open(f"{args.runs}/animals-{args.score_lora}-{bits}.json", "w"), indent=1)
        return

    A, B = make_lora(W, cfg, args.rank)
    scale = (args.alpha if args.alpha else 2 * args.rank) / args.rank
    n = sum(a.numel() + b.numel() for a, b in zip(A.values(), B.values()))
    print(f"rank {args.rank}, scale {scale:g}: {n:,} weights, {n / 1e6:.2f} MB at 8 bits "
          f"({n / sum(v.numel() for v in W.values()):.2%} of the model)", flush=True)
    net = LoraNet(W, cfg, A, B, scale)
    report("before training", net, tok, test)

    params = list(A.values()) + list(B.values())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rnd = random.Random(0)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, mask = batch(tok, rnd.sample(train, args.batch))
        lg = net.forward(ids[:, :-1])
        loss = (F.cross_entropy(lg.transpose(1, 2), ids[:, 1:], reduction="none") * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 25 == 0:
            print(f"step {step}: loss {loss.item():.4f}, lr {lr:.1e}, {(time.time() - t0) / step:.2f} s a step",
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            report(f"step {step}", net, tok, test)

    tag = f"rank {args.rank}"
    rows = copy_scores(net, tok, test, tag)
    if args.out:
        out = f"{args.art}/{args.out}"
        os.makedirs(out, exist_ok=True)
        save_safetensors(f"{out}/lora.safetensors",
                         {**{k + ".lora_A": v.detach() for k, v in A.items()},
                          **{k + ".lora_B": v.detach() for k, v in B.items()}})
        json.dump({"base": args.base, "rank": args.rank, "scale": scale, "targets": TARGETS},
                  open(f"{out}/lora.json", "w"), indent=1)
        json.dump(rows, open(f"{args.runs}/animals-lora-r{args.rank}.json", "w"), indent=1)
        print(f"LoRA in {out}/", flush=True)


if __name__ == "__main__":
    main()
