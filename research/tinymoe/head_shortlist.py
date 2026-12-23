"""How well the thin head's rough pass finds the tokens the board samples from.

    uv run python -m research.tinymoe.head_shortlist [--hf artifacts/tinymoe/hf_dense_3k] [--ranks 64] [--keep 512]

The thin head (export.py --lowrank R --keep K, runtime/moe.h) scores every token roughly with a
rank-R copy of the head, then scores only the K best exactly. The board samples from the 40 most
likely tokens at a temperature of 0.7. For each position of research/cardmoe/bpb.py's TinyStories
and WikiText texts, with the board's rounding, this reports:

  same top-40   the share of positions where the K include all of the true top 40
  sampling TV   the total variation between what the board would sample from with the full head
                and with the thin head

and the share of the head's weights read. Two rough copies:

  plain      the top R directions of the rounded head's SVD, as export.py makes it
  weighted   the rank R that best matches the head's scores on the hidden states of separate
             calibration text (the start of WikiText, before the scored slice): the SVD of the
             head times the Cholesky factor of their covariance
"""
import argparse
import os

import torch

from research.cardmoe.bpb import load_tok, texts, windows
from research.cardmoe.prune_refit_tinymoe import ROOT, head_inputs, load
from research.tinymoe.mixtral import clean_wikitext, dequant, quant

TOP, TEMP = 40, 0.7


def rough_copy(H, r, X=None):
    """A [V, r] and B [r, D] with A @ B close to H: plain SVD, or closest in scores on X."""
    H = H.double()
    if X is None:
        U, S, Vt = torch.linalg.svd(H, full_matrices=False)
        return U[:, :r] * S[:r], Vt[:r]
    C = X.T @ X / len(X)
    C += 1e-6 * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype)
    L = torch.linalg.cholesky(C)
    U, S, Vt = torch.linalg.svd(H @ L, full_matrices=False)
    return U[:, :r] * S[:r], torch.linalg.solve_triangular(L, Vt[:r], upper=False, left=False)


def check(X, H, A, B, keep):
    """same top-40 share and mean sampling TV over positions X [N, D], board head H [V, D]."""
    same, tv = 0, 0.0
    for s in range(0, len(X), 256):                    # in chunks: [N, V] in float64 is large
        exact = X[s:s + 256] @ H.T
        rough = (X[s:s + 256] @ B.T) @ A.T
        for e, r in zip(exact, rough):
            top = e.topk(TOP).indices
            cand = r.topk(keep).indices
            p = torch.zeros_like(e)
            p[top] = (e[top] / TEMP).softmax(0)
            q = torch.zeros_like(e)
            qt = e[cand].topk(min(TOP, keep))
            q[cand[qt.indices]] = (qt.values / TEMP).softmax(0)
            tv += 0.5 * (p - q).abs().sum().item()
            same += int(torch.isin(top, cand).all())
    return same / len(X), tv / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=os.path.join(ROOT, "artifacts", "tinymoe", "hf_dense_3k"))
    ap.add_argument("--ranks", type=int, nargs="+", default=[32, 64, 96])
    ap.add_argument("--keep", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--bytes", type=int, default=20000, help="of each text")
    ap.add_argument("--calib-windows", type=int, default=40)
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = load_tok(os.path.join(a.hf, "tokenizer.json"))
    bos = 1
    m = load(a.hf).quantised()                 # the board's rounding, int8 attention cache
    m.kv8 = True
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    wins = [w[:-1] for v in texts(a.bytes).values() for d in v for w in windows([bos] + enc(d)) if len(w) > 1]
    X = head_inputs(m, wins)                   # one row per predicted position
    wiki = clean_wikitext(open(os.path.join(ROOT, "artifacts", "tinymoe", "wiki.txt")).read())[:90000]
    ids = enc(wiki)
    calib = [[bos] + ids[i:i + 255] for i in range(0, len(ids) - 255, 255)][: a.calib_windows]
    Xc = head_inputs(m, calib)
    H = m.W["lm_head.weight"].double()         # already rounded to the board's 4 bits
    V, D = H.shape
    print(f"positions {len(X)}, calibration positions {len(Xc)}")
    for r in a.ranks:
        for mode in ("plain", "weighted"):
            A, B = rough_copy(H, r, Xc if mode == "weighted" else None)
            A = dequant(*quant(A.float())).double()   # head_a is stored at 4 bits too
            for k in a.keep:
                same, tv = check(X, H, A, B, k)
                read = (V * r + r * D + k * D) / (V * D)
                print(f"{mode:8s} r={r:<3d} keep {k:<4d}  head weights read {read:5.1%}  "
                      f"same top-40 {same:6.1%}  sampling TV {tv:.4f}", flush=True)


if __name__ == "__main__":
    main()
