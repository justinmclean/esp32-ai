"""The prune-and-refit test of prune_refit.py on TinyMoE-100m-2x8, in float on the CPU.

    uv run python -m research.cardmoe.prune_refit_tinymoe [--hf artifacts/tinymoe/hf] [--keep 0.5 0.25]
        [--head-ranks 128 256] [--vocab 4000 8000]          (--keep with no shares skips the experts)

The same three steps (score neurons, keep the top share of each layer, refit each expert's w2 by
ridge least squares), with calibration text from the start of WikiText, before the slice the
quality is measured on. Quality is bits per byte on research/cardmoe/bpb.py's TinyStories and
WikiText texts. There is no facts check: the uncut model already fails one (it picks the right
capital of four 5 times in 20, chance, and writes "The capital of France is the capital of the
United States"), so it has no facts for cutting to lose.

Two more cuts, of the 12.3M-weight output head, each on the uncut experts:

  head rank   the head [V, D] replaced by two thin matrices [V, r] and [r, D]. Plain: the top r
              directions of its SVD. Weighted: the rank r that best matches the head's logits on
              the calibration text's final hidden states (the SVD of the head times the Cholesky
              factor of their covariance), the head's version of the experts' refit.
  vocab       a head that can only write the K tokens commonest in a separate sample (FineWeb and
              TinyStories training text). On the tokens it can still write it does no worse (the
              others' probability goes to them), so its cost is the share of each text's tokens
              it can no longer write, counted here. The input table stays whole: a token reads one
              row of it, so it costs storage, not time.
"""
import argparse
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch

from research.cardmoe.bpb import bits_mixtral, load_tok, texts
from research.cardmoe.prune_refit import RIDGES, prune_experts
from research.tinymoe.mixtral import Model, clean_wikitext
from research.tinystories.train import variant_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class Got(Exception):
    pass


class Capture(Model):
    """Stops the forward pass at layer `want` and hands back its feed-forward input. With
    `record` a list, also keeps every input to the head; `watch` maps weight names to lists
    that get every input to those matrices."""
    want = None
    record = None
    watch = {}

    def mv(self, a, w):
        if self.record is not None and w is self.W["lm_head.weight"]:
            self.record.append(a)
        for key, got in self.watch.items():
            if w is self.W[key]:
                got.append(a)
        return super().mv(a, w)

    def routing(self, l, h, ids):
        if l == self.want:
            raise Got(h)
        return super().routing(l, h, ids)


def load(hf):
    m = Capture(hf)
    m.skip, m.kv8 = 0.0, False            # float, both experts, as the model was trained
    return m


def layer_inputs(m, wins, layer):
    m.want, hs = layer, []
    for w in wins:
        try:
            m.forward(w)
        except Got as g:
            hs.append(g.args[0])
    m.want = None
    h = torch.cat(hs)
    wts, sel = m.routing(layer, h, None).softmax(-1).topk(m.TOPK, -1)
    return h.double(), sel, (wts / wts.sum(-1, keepdim=True)).double()


def cut_layer(m, orig, layer, wins, keep, mode, rng):
    p = f"model.layers.{layer}.block_sparse_moe.experts."
    get = lambda n: torch.stack([orig.W[p + f"{e}.{n}.weight"].T for e in range(m.E)]).double()  # noqa: E731
    W1, W3, W2 = get("w1"), get("w3"), get("w2")          # [E, D, F], [E, D, F], [E, F, D]
    h, sel, wts = layer_inputs(m, wins, layer)
    mask, new2, err = prune_experts(h, sel, wts, W1, W3, W2, keep, mode, rng)
    for e in range(m.E):
        k = mask[e]
        m.W[p + f"{e}.w1.weight"] = torch.where(k[:, None], orig.W[p + f"{e}.w1.weight"], 0)
        m.W[p + f"{e}.w3.weight"] = torch.where(k[:, None], orig.W[p + f"{e}.w3.weight"], 0)
        m.W[p + f"{e}.w2.weight"] = new2[e].T.float().contiguous()
    return err


def head_inputs(m, wins):
    m.record = []
    for w in wins:
        m.forward(w)
    X, m.record = torch.cat(m.record).double(), None
    return X


def low_rank(H, r, X=None):
    """A rank-r head: plain SVD, or, given the head's inputs X, the rank r closest in logits on them."""
    H = H.double()
    if X is None:
        U, S, Vt = torch.linalg.svd(H, full_matrices=False)
        return ((U[:, :r] * S[:r]) @ Vt[:r]).float()
    C = X.T @ X / len(X)
    C += 1e-6 * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype)
    L = torch.linalg.cholesky(C)                           # C = L L^T, so |X H^T| is |(X L^-T)(H L)^T|
    U, S, Vt = torch.linalg.svd(H @ L, full_matrices=False)
    Y = (U[:, :r] * S[:r]) @ Vt[:r]
    return torch.linalg.solve_triangular(L, Y, upper=False, left=False).float()


def inputs_to(m, wins, key):
    """Every input row the matrix `key` sees on the calibration windows."""
    m.watch = {key: []}
    for w in wins:
        m.forward(w)
    X, m.watch = torch.cat(m.watch[key]).double(), {}
    return X


def ridge_split(A, Y):
    """Ridge least squares A W = Y fitted on the first half of the rows, ridge chosen on the second."""
    n = len(A) // 2
    G, R = A[:n].T @ A[:n], A[:n].T @ Y[:n]
    scale = G.diagonal().mean().clamp_min(1e-12)
    best = None
    for r in RIDGES:
        W = torch.linalg.solve(G + r * scale * torch.eye(len(G), dtype=G.dtype), R)
        err = ((A[n:] @ W - Y[n:]).pow(2).sum() / Y[n:].pow(2).sum().clamp_min(1e-12)).item()
        if best is None or err < best[0]:
            best = (err, W)
    return best[1], best[0]


def low_rank_rows(E, r, counts=None):
    """The input table [V, D] projected onto r directions: the top r of its SVD, or with
    counts, of its rows weighted by how often each token occurs (plus one)."""
    E = E.double()
    Ew = E if counts is None else E * torch.from_numpy(np.sqrt(counts + 1.0))[:, None]
    P = torch.linalg.svd(Ew, full_matrices=False)[2][:r]
    return (E @ P.T @ P).float()


def cut_heads(m, orig, layer, wins, n_keep, refit):
    """Keep layer's n_keep attention heads with the most output energy on the calibration text;
    with refit, fit new o_proj columns for them to the full attention's output. Returns the
    kept heads and the held-out fit error."""
    key = f"model.layers.{layer}.self_attn.o_proj.weight"
    O = inputs_to(m, wins, key)                            # [N, H * Dh], every head's output
    Wo, Dh = orig.W[key].double(), m.Dh
    energy = torch.stack([(O[:, h * Dh:(h + 1) * Dh] @ Wo[:, h * Dh:(h + 1) * Dh].T).pow(2).sum()
                          for h in range(m.H)])
    kept = energy.argsort(descending=True)[:n_keep].sort().values
    cols = torch.cat([torch.arange(h * Dh, (h + 1) * Dh) for h in kept.tolist()])
    new, err = torch.zeros_like(Wo), None
    if refit:
        W, err = ridge_split(O[:, cols], O @ Wo.T)
        new[:, cols] = W.T
    else:
        new[:, cols] = Wo[:, cols]
    m.W[key] = new.float()
    return kept.tolist(), err


def compress_attn(m, orig, layer, wins, share):
    """Each of layer's q, k, v and o matrices replaced by the rank (share of its smaller side)
    closest to it in output on the calibration text, o fitted after q, k and v. Returns weights."""
    p, total = f"model.layers.{layer}.self_attn.", 0
    X = inputs_to(m, wins, p + "q_proj.weight")
    for n in ("q", "k", "v"):
        W = orig.W[p + f"{n}_proj.weight"]
        r = round(share * min(W.shape))
        m.W[p + f"{n}_proj.weight"] = low_rank(W, r, X)
        total += min(r * sum(W.shape), W.numel())
    W = orig.W[p + "o_proj.weight"]
    r = round(share * min(W.shape))
    m.W[p + "o_proj.weight"] = low_rank(W, r, inputs_to(m, wins, p + "o_proj.weight"))
    return total + min(r * sum(W.shape), W.numel())


def token_counts(tok, n_docs, n_story_tokens):
    """TinyMoE token counts over FineWeb documents and TinyStories training text."""
    counts = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    pf = pq.ParquetFile(os.path.join(ROOT, "artifacts", "fineweb", "000_00000.parquet"))
    done = 0
    for batch in pf.iter_batches(batch_size=500, columns=["text"]):
        for t in batch.column("text").to_pylist():
            np.add.at(counts, tok.encode(t, add_special_tokens=False).ids, 1)
            done += 1
            if done >= n_docs:
                break
        if done >= n_docs:
            break
    ts_tok = load_tok(variant_dir(4096) / "tokenizer.json")
    train = np.memmap(variant_dir(4096) / "train.bin", dtype=np.uint16, mode="r")[:n_story_tokens]
    np.add.at(counts, tok.encode(ts_tok.decode([int(i) for i in train]), add_special_tokens=False).ids, 1)
    return counts


def quality(m, tok, bos, docs, n_bytes):
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    out = {k: bits_mixtral(m, v, enc, bos) / n_bytes[k] for k, v in docs.items()}   # bits per byte
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=os.path.join(ROOT, "artifacts", "tinymoe", "hf"))
    ap.add_argument("--keep", type=float, nargs="*", default=[0.5, 0.25, 0.125, 0.0625])
    ap.add_argument("--head-ranks", type=int, nargs="*", default=[64, 128, 192, 256])
    ap.add_argument("--vocab", type=int, nargs="*", default=[2000, 4000, 8000, 16000])
    ap.add_argument("--combine", action="store_true",
                    help="cut experts (score+refit) then the head (weighted) at every --keep and --head-ranks pair, only")
    ap.add_argument("--embed-ranks", type=int, nargs="*", default=[], help="input table ranks to try")
    ap.add_argument("--attn-heads", type=int, nargs="*", default=[], help="attention heads to keep per layer, of 8")
    ap.add_argument("--attn-ranks", type=float, nargs="*", default=[],
                    help="attention matrix ranks to try, as a share of each matrix's smaller side")
    ap.add_argument("--trims", nargs="*", default=[],
                    help="combined trims HEAD:INPUT:HEADS, e.g. 256:192:4 (output head rank, input table rank, "
                         "attention heads kept); 0 leaves that part whole. Input first, then attention layer "
                         "by layer, then the head, each fitted on the model as cut so far")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="other models in TinyMoE's format (e.g. artifacts/tinymoe/hf_dense_10k) to score as they are")
    ap.add_argument("--count-docs", type=int, default=2000, help="FineWeb documents to count tokens in")
    ap.add_argument("--count-stories", type=int, default=500000, help="TinyStories training tokens to count in")
    ap.add_argument("--modes", nargs="+", default=["score", "score+refit", "random+refit"])
    ap.add_argument("--calib-windows", type=int, default=40, help="256-token WikiText windows to fit on")
    ap.add_argument("--bytes", type=int, default=20000, help="of each text to score")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "tinymoe-prune-refit.json"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = load_tok(os.path.join(a.hf, "tokenizer.json"))
    bos = 1
    docs = texts(a.bytes)
    n_bytes = {k: sum(len(d.encode()) for d in v) for k, v in docs.items()}
    wiki = clean_wikitext(open(os.path.join(ROOT, "artifacts", "tinymoe", "wiki.txt")).read())[:90000]
    ids = tok.encode(wiki, add_special_tokens=False).ids
    wins = [[bos] + ids[i:i + 255] for i in range(0, len(ids) - 255, 255)][: a.calib_windows]

    orig = load(a.hf)
    E, F = orig.E, orig.F
    other = sum(v.numel() for k, v in orig.W.items() if ".experts." not in k)
    expert_w = lambda keep: round(keep * E * F) * orig.L * 3 * orig.D  # noqa: E731
    rows = [dict(mode="original", keep=1.0, weights=other + expert_w(1.0), **quality(orig, tok, bos, docs, n_bytes))]
    print(json.dumps(rows[-1]), flush=True)

    for path in a.compare:
        m = load(path)
        rows.append(dict(mode=os.path.basename(path.rstrip("/")), keep=1.0,
                         weights=sum(v.numel() for v in m.W.values()), **quality(m, tok, bos, docs, n_bytes)))
        print(json.dumps(rows[-1]), flush=True)

    attn_full = sum(v.numel() for k, v in orig.W.items() if "self_attn" in k)
    if a.embed_ranks:
        Emb = orig.W["model.embed_tokens.weight"]
        V, D = Emb.shape
        counts = token_counts(tok, a.count_docs, a.count_stories)
        for r in a.embed_ranks:
            for mode in ("plain", "by use"):
                m = load(a.hf)
                m.W["model.embed_tokens.weight"] = low_rank_rows(Emb, r, counts if mode == "by use" else None)
                rows.append(dict(mode=f"input {mode}", keep=1.0, rank=r,
                                 weights=other - V * D + r * (V + D) + expert_w(1.0), **quality(m, tok, bos, docs, n_bytes)))
                print(json.dumps(rows[-1]), flush=True)

    for n_keep in a.attn_heads:
        for refit in (False, True):
            m, attn = load(a.hf), 0
            errs = []
            for l in range(m.L):
                kept, err = cut_heads(m, orig, l, wins, n_keep, refit)
                kv = len({h // (m.H // m.KV) for h in kept})
                attn += 2 * n_keep * m.Dh * m.D + 2 * kv * m.Dh * m.D
                errs.append(err)
            rows.append(dict(mode="heads" + ("+refit" if refit else ""), keep=n_keep / m.H,
                             weights=other - attn_full + attn + expert_w(1.0),
                             held_out_rel_err=round(float(np.mean(errs)), 4) if refit else None,
                             **quality(m, tok, bos, docs, n_bytes)))
            print(json.dumps(rows[-1]), flush=True)

    for share in a.attn_ranks:
        m = load(a.hf)
        attn = sum(compress_attn(m, orig, l, wins, share) for l in range(m.L))
        rows.append(dict(mode="attn rank", keep=share, weights=other - attn_full + attn + expert_w(1.0),
                         **quality(m, tok, bos, docs, n_bytes)))
        print(json.dumps(rows[-1]), flush=True)

    if a.trims:
        counts = token_counts(tok, a.count_docs, a.count_stories)
        Emb, H = orig.W["model.embed_tokens.weight"], orig.W["lm_head.weight"]
        V, D = H.shape
        for t in a.trims:
            hr, ir, nh = (int(x) for x in t.split(":"))
            m, w, errs = load(a.hf), other + expert_w(1.0), []
            if ir:
                m.W["model.embed_tokens.weight"] = low_rank_rows(Emb, ir, counts)
                w += ir * (V + D) - V * D
            if nh:
                attn = 0
                for l in range(m.L):
                    kept, err = cut_heads(m, orig, l, wins, nh, True)
                    attn += 2 * nh * m.Dh * m.D + 2 * len({h // (m.H // m.KV) for h in kept}) * m.Dh * m.D
                    errs.append(err)
                w += attn - attn_full
            if hr:
                m.W["lm_head.weight"] = low_rank(H, hr, head_inputs(m, wins))
                w += hr * (V + D) - V * D
            rows.append(dict(mode=f"trim {t}", keep=1.0, weights=w,
                             held_out_rel_err=round(float(np.mean(errs)), 4) if errs else None,
                             **quality(m, tok, bos, docs, n_bytes)))
            print(json.dumps(rows[-1]), flush=True)

    if a.combine:
        H = orig.W["lm_head.weight"]
        V, D = H.shape
        for keep in a.keep:
            for r in a.head_ranks:
                m = load(a.hf)
                rng = np.random.default_rng(0)
                errs = [cut_layer(m, orig, l, wins, keep, "score+refit", rng) for l in range(m.L)]
                m.W["lm_head.weight"] = low_rank(H, r, head_inputs(m, wins))   # fitted to the cut model
                rows.append(dict(mode="both", keep=keep, rank=r, weights=other - V * D + r * (V + D) + expert_w(keep),
                                 held_out_rel_err=round(float(np.mean(errs)), 4), **quality(m, tok, bos, docs, n_bytes)))
                print(json.dumps(rows[-1]), flush=True)
        a.keep, a.head_ranks, a.vocab = [], [], []

    for keep in a.keep:
        for mode in a.modes:
            m = load(a.hf)
            rng = np.random.default_rng(0)
            errs = [cut_layer(m, orig, l, wins, keep, mode, rng) for l in range(m.L)]
            rows.append(dict(mode=mode, keep=keep, weights=other + expert_w(keep),
                             held_out_rel_err=None if errs[0] is None else round(float(np.mean(errs)), 4),
                             **quality(m, tok, bos, docs, n_bytes)))
            print(json.dumps(rows[-1]), flush=True)

    if a.head_ranks:
        X = head_inputs(orig, wins)
        H = orig.W["lm_head.weight"]
        V, D = H.shape
        for r in a.head_ranks:
            for mode in ("plain", "weighted"):
                m = load(a.hf)
                m.W["lm_head.weight"] = low_rank(H, r, X if mode == "weighted" else None)
                rows.append(dict(mode=f"head {mode}", keep=1.0, rank=r,
                                 weights=other - V * D + r * (V + D) + expert_w(1.0), **quality(m, tok, bos, docs, n_bytes)))
                print(json.dumps(rows[-1]), flush=True)

    vocab_rows = []
    if a.vocab:
        counts = token_counts(tok, a.count_docs, a.count_stories)
        rank = np.argsort(-counts, kind="stable")
        eval_ids = {k: np.concatenate([tok.encode(d, add_special_tokens=False).ids for d in v]) for k, v in docs.items()}
        for K in a.vocab:
            keep = np.zeros(len(counts), dtype=bool)
            keep[rank[:K]] = True
            keep[[0, 1, 2]] = True                         # unknown, start and end of text
            row = dict(tokens=K, head_weights=K * orig.D)
            row.update({f"{k}_missed": float(1 - keep[ids].mean()) for k, ids in eval_ids.items()})
            vocab_rows.append(row)
            print(json.dumps(row), flush=True)

    print(f"\n{'mode':14s} {'keep':>6s} {'weights':>8s} {'stories':>8s} {'wiki':>6s} {'fit err':>8s}")
    for r in rows:
        err = "" if r.get("held_out_rel_err") is None else f"{r['held_out_rel_err']:.3f}"
        mode = r["mode"] + (f" r{r['rank']}" if "rank" in r else "")
        print(f"{mode:14s} {r['keep']:6.3f} {r['weights'] / 1e6:7.1f}M {r['tinystories']:8.3f} "
              f"{r['wikitext']:6.3f} {err:>8s}")
    if vocab_rows:
        print(f"\n{'tokens':>7s} {'head':>6s}  {'stories missed':>14s} {'wiki missed':>11s}")
        for r in vocab_rows:
            print(f"{r['tokens']:7d} {r['head_weights'] / 1e6:5.2f}M  {r['tinystories_missed']:14.2%} {r['wikitext_missed']:11.2%}")
    with open(a.out, "w") as f:
        json.dump(dict(cuts=rows, vocab=vocab_rows), f, indent=2)


if __name__ == "__main__":
    main()
