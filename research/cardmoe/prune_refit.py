"""Cut a trained cardmoe gpu model's expert neurons with no training, then refit what is left.

    uv run python -m research.cardmoe.prune_refit [--run runs/cardmoe-gpu-lp1-s0.pt] [--keep 0.5 0.25 0.125]

The method from github.com/ParkingSoman/Cale_Experimentation (research/qwen4_35b_lab/decomposition/
hyperlab), reduced to this model:

  1. Score: run calibration text through the model. A neuron's score is how strongly it fires on
     the tokens routed to its expert, weighted by the router (root of the summed squares), times
     the length of its output row in w2.
  2. Keep the top share of each layer's neurons, ranked across all its experts, and zero the rest
     (their w1 and w3 columns and w2 row, so they add nothing).
  3. Refit: for each expert, a ridge least-squares fit of new w2 rows for its kept neurons, so the
     expert's routed output matches the original expert's on the same input. Fitted on half the
     calibration tokens; the ridge is chosen by the error on the other half.

Layers are done in order, each fitted on the input the already-cut layers before it give.
Attention, norms, routers and the head are not touched. Every share is also run without the
refit, and with random neurons plus the refit, to show what each step adds.

Quality is validation loss in nats per token on the fixed validation batches evaluate.py uses,
next to the dense arm's, which is the same compute per token at 8.9M weights.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from research.cardmoe.evaluate import val_loss
from research.cardmoe.model import Config, MoeLM
from research.tinystories.train import Batcher, get_device, variant_dir

RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)    # times the mean diagonal of the activation Gram


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MoeLM(Config(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["state"])
    return model


@torch.no_grad()
def layer_inputs(model, idx, layer):
    """The feed-forward input of `layer` and its routing, for token windows idx [B, T]."""
    x = model.tok_emb(idx)
    for blk in model.blocks[:layer]:
        x, _ = blk(x, model.cos, model.sin)
    blk = model.blocks[layer]
    x = x + blk.attn(blk.attn_norm(x), model.cos, model.sin)
    h = blk.ffn_norm(x)
    wts, sel = blk.router(h).float().softmax(-1).topk(model.cfg.top_k, -1)
    wts = wts / wts.sum(-1, keepdim=True)
    return h.reshape(-1, h.shape[-1]), sel.reshape(-1, sel.shape[-1]), wts.reshape(-1, wts.shape[-1])


def expert_rows(h, sel, wts, e):
    """Inputs routed to expert e and their router weights."""
    t, k = (sel == e).nonzero(as_tuple=True)
    return h[t].double(), wts[t, k].double()[:, None]


def acts(x, w, W1, W3):
    return F.silu(x @ W1) * (x @ W3) * w


@torch.no_grad()
def prune_experts(h, sel, wts, W1, W3, W2, keep, mode, rng):
    """One layer's experts, float64 on the CPU: W1, W3 [E, D, C], W2 [E, C, D]; h [N, D] the
    layer's feed-forward input, sel / wts [N, k] its routing. mode: score, score+refit or
    random+refit. Returns the kept neurons [E, C], the new W2 and the mean held-out fit error."""
    E, D, C = W1.shape
    half = torch.zeros(h.shape[0], dtype=torch.bool)
    half[: h.shape[0] // 2] = True                             # the first half of the windows fits

    score = torch.zeros(E, C, dtype=torch.float64)
    for e in range(E):
        x, w = expert_rows(h, sel, wts, e)
        if len(x):
            score[e] = acts(x, w, W1[e], W3[e]).pow(2).sum(0).sqrt() * W2[e].norm(dim=1)
    n_keep = max(1, round(keep * E * C))
    if mode.startswith("random"):
        order = torch.tensor(rng.permutation(E * C))
    else:
        order = score.flatten().argsort(descending=True)
    mask = torch.zeros(E * C, dtype=torch.bool)
    mask[order[:n_keep]] = True
    mask = mask.view(E, C)

    errs, new2 = [], torch.zeros(E, C, D, dtype=torch.float64)
    for e in range(E):
        k = mask[e]
        if not k.any():
            continue
        new2[e][k] = W2[e][k]
        if mode.endswith("refit"):
            t, slot = (sel == e).nonzero(as_tuple=True)
            x, w = h[t].double(), wts[t, slot].double()[:, None]
            a = acts(x, w, W1[e][:, k], W3[e][:, k])              # kept neurons' activations
            y = acts(x, w, W1[e], W3[e]) @ W2[e]                   # the original expert's output
            fit = half[t]
            A, Y, Ab, Yb = a[fit], y[fit], a[~fit], y[~fit]
            G, R = A.T @ A, A.T @ Y
            scale = G.diagonal().mean().clamp_min(1e-12)
            best = None
            for r in RIDGES:
                Wf = torch.linalg.solve(G + r * scale * torch.eye(len(G), dtype=G.dtype), R)
                err = ((Ab @ Wf - Yb).pow(2).sum() / Yb.pow(2).sum().clamp_min(1e-12)).item()
                if best is None or err < best[0]:
                    best = (err, Wf)
            new2[e][k] = best[1]
            errs.append(best[0])
    return mask, new2, float(np.mean(errs)) if errs else None


@torch.no_grad()
def cut_layer(model, orig, layer, idx, keep, mode, rng):
    """Cut one cardmoe layer's experts to `keep` of their neurons."""
    blk, oblk = model.blocks[layer].experts, orig.blocks[layer].experts
    h, sel, wts = (t.cpu() for t in layer_inputs(model, idx, layer))   # float64 on the CPU (MPS has none)
    W1, W3, W2 = (w.detach().cpu().double() for w in (oblk.w1, oblk.w3, oblk.w2))
    mask, new2, err = prune_experts(h, sel, wts, W1, W3, W2, keep, mode, rng)
    kd = mask.to(blk.w1.device)
    blk.w1.copy_(torch.where(kd[:, None, :], oblk.w1, 0))
    blk.w3.copy_(torch.where(kd[:, None, :], oblk.w3, 0))
    blk.w2.copy_(new2.to(blk.w2.device, blk.w2.dtype))
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/cardmoe-gpu-lp1-s0.pt")
    ap.add_argument("--dense", default="runs/cardmoe-dense-lp1-s0.pt")
    ap.add_argument("--keep", type=float, nargs="+", default=[0.5, 0.25, 0.125, 0.0625, 0.03])
    ap.add_argument("--modes", nargs="+", default=["score", "score+refit", "random+refit"])
    ap.add_argument("--calib-windows", type=int, default=32, help="512-token training windows to fit on")
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--out", default="runs/cardmoe-prune-refit.json")
    a = ap.parse_args()

    device = get_device()
    orig = load(a.run, device)
    cfg = orig.cfg
    assert cfg.arm == "gpu", "written for the gpu arm: routed experts only, no shared expert"
    val_b = Batcher("val", 16, cfg.seq_len, device, variant_dir(cfg.vocab_size))
    calib = Batcher("train", a.calib_windows, cfg.seq_len, device, variant_dir(cfg.vocab_size), seed=7)()[0]

    E, D, C = orig.blocks[0].experts.w1.shape
    other = sum(p.numel() for n, p in orig.named_parameters() if ".experts." not in n)
    rows = [dict(mode="original", keep=1.0, weights=other + cfg.n_layers * E * C * 3 * D,
                 loss=val_loss(orig, val_b, a.eval_iters))]
    dense = load(a.dense, device)
    rows.append(dict(mode="dense arm", keep=None, weights=sum(p.numel() for p in dense.parameters()),
                     loss=val_loss(dense, val_b, a.eval_iters)))
    del dense
    for r in rows:
        print(json.dumps(r), flush=True)

    for keep in a.keep:
        for mode in a.modes:
            model = load(a.run, device)
            rng = np.random.default_rng(0)
            errs = [cut_layer(model, orig, l, calib, keep, mode, rng) for l in range(cfg.n_layers)]
            kept = round(keep * E * C) * cfg.n_layers
            row = dict(mode=mode, keep=keep, weights=other + kept * 3 * D,
                       loss=val_loss(model, val_b, a.eval_iters),
                       held_out_rel_err=None if errs[0] is None else round(float(np.mean(errs)), 4))
            rows.append(row)
            print(json.dumps(row), flush=True)

    print(f"\n{'mode':14s} {'keep':>6s} {'weights':>8s} {'loss':>7s} {'fit err':>8s}")
    for r in rows:
        keep = "-" if r["keep"] is None else f"{r['keep']:.3f}"
        err = "" if r.get("held_out_rel_err") is None else f"{r['held_out_rel_err']:.3f}"
        print(f"{r['mode']:14s} {keep:>6s} {r['weights'] / 1e6:7.1f}M {r['loss']:7.3f} {err:>8s}")
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
