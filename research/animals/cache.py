"""Answer from a saved attention cache instead of reading the passage in, and check that it
gives the same answers. The cache is kept as the board keeps it (runtime/moe.h): int8 keys and
values, one float scale per position and kv head, so it can be written to the card as is.

    python -I research/animals/cache.py artifacts/tinymoe/hf_qa_w1 artifacts/animals

For every held-out question: build the passage's cache, save it in the board's layout and read
it back, then answer from it with copy-only decoding, and compare with answering from the whole
prompt (qa.answer). Also compares the first answer token's logits.

Tokenising: the passage part is "{title}: {passage}\\n". The question part must be tokenised
as it was in training, after a newline, so it is tokenised as "\\n" + question and everything up
to and including the newline token is dropped (otherwise the tokeniser starts it with a space
marker the model never saw there).
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
import qa  # noqa: E402
from qa import DEV, DenseNet, NEWLINE  # noqa: E402
from mixtral import load_safetensors  # noqa: E402


def passage_ids(tok, ex):
    return [1] + tok.encode(f"{ex['title']}: {ex['passage']}\n", add_special_tokens=False).ids


def question_ids(tok, ex):
    ids = tok.encode(f"\nQuestion: {ex['question']}\nAnswer:", add_special_tokens=False).ids
    return ids[ids.index(NEWLINE) + 1:]


def q8(t):
    """int8 codes and one scale per vector, as the board stores them."""
    s = t.abs().amax(-1, keepdim=True)
    s = torch.where(s == 0, torch.ones_like(s), s) / 127
    return torch.round(t / s).to(torch.int8), s[..., 0].float()


@torch.no_grad()
def forward(net, ids, past=None):
    """Logits for ids [T], after the cached positions in past; returns (logits, new past).
    past is per layer (k codes [KV, P, Dh] int8, k scales [KV, P], v codes, v scales)."""
    T, P = len(ids), 0 if past is None else past[0][0].shape[1]
    H, KV, Dh, D = net.H, net.KV, net.Dh, net.D
    x = net.w("model.embed_tokens.weight")[torch.tensor(ids, device=DEV)][None]
    cos, sin = net.rope_tables(T, start=P)
    mask = torch.ones(T, P + T, dtype=torch.bool, device=DEV).tril(P)
    new = []
    for l in range(net.L):
        p = f"model.layers.{l}."
        h = net.rms(x, net.W[p + "input_layernorm.weight"])
        q = (h @ net.w(p + "self_attn.q_proj.weight").T).view(1, T, H, Dh).transpose(1, 2)
        k = (h @ net.w(p + "self_attn.k_proj.weight").T).view(1, T, KV, Dh).transpose(1, 2)
        v = (h @ net.w(p + "self_attn.v_proj.weight").T).view(1, T, KV, Dh).transpose(1, 2)
        q, k = net.rope(q, cos, sin), net.rope(k, cos, sin)
        kc, ks = q8(k[0])
        vc, vs = q8(v[0])
        if past is not None:
            pk, pks, pv, pvs = past[l]
            kc, ks = torch.cat([pk, kc], 1), torch.cat([pks, ks], 1)
            vc, vs = torch.cat([pv, vc], 1), torch.cat([pvs, vs], 1)
        new.append((kc, ks, vc, vs))
        kf = (kc.float() * ks[..., None])[None].repeat_interleave(H // KV, 1)
        vf = (vc.float() * vs[..., None])[None].repeat_interleave(H // KV, 1)
        o = F.scaled_dot_product_attention(q, kf, vf, attn_mask=mask).transpose(1, 2).reshape(1, T, D)
        x = x + o @ net.w(p + "self_attn.o_proj.weight").T
        h = net.rms(x, net.W[p + "post_attention_layernorm.weight"])
        x = x + net.experts(l, h.reshape(T, D)).view(1, T, D)
    return (net.rms(x, net.W["model.norm.weight"]) @ net.w("lm_head.weight").T)[0], new


def to_board(past):
    """The board's layout: all k codes [layer][pos][kv x dh], all v codes, then the k scales
    [layer][pos][kv] and v scales as float32. A loader copies each into its attention cache."""
    kc = np.stack([p[0].permute(1, 0, 2).cpu().numpy() for p in past])
    vc = np.stack([p[2].permute(1, 0, 2).cpu().numpy() for p in past])
    ks = np.stack([p[1].T.cpu().numpy() for p in past]).astype("<f4")
    vs = np.stack([p[3].T.cpu().numpy() for p in past]).astype("<f4")
    return kc.tobytes() + vc.tobytes() + ks.tobytes() + vs.tobytes()


def from_board(b, L, KV, Dh):
    n = len(b) // (L * KV * (2 * Dh + 8))            # positions
    c = L * n * KV * Dh
    kc = np.frombuffer(b, np.int8, c, 0).reshape(L, n, KV, Dh)
    vc = np.frombuffer(b, np.int8, c, c).reshape(L, n, KV, Dh)
    ks = np.frombuffer(b, "<f4", L * n * KV, 2 * c).reshape(L, n, KV)
    vs = np.frombuffer(b, "<f4", L * n * KV, 2 * c + 4 * L * n * KV).reshape(L, n, KV)
    t = lambda a, dt: torch.from_numpy(a.copy()).to(DEV, dt)
    return [(t(kc[l].transpose(1, 0, 2), torch.int8), t(ks[l].T, torch.float32),
             t(vc[l].transpose(1, 0, 2), torch.int8), t(vs[l].T, torch.float32)) for l in range(L)]


@torch.no_grad()
def answer_cached(net, tok, ex, past, limit=16):
    """qa.answer with copy=True, but the passage comes from the cache."""
    q = question_ids(tok, ex)
    src = tok.encode(f"{ex['title']}: {ex['passage']}", add_special_tokens=False).ids
    out, live, first = [], None, None
    for _ in range(limit):
        lg = forward(net, q + out, past)[0][-1]
        if first is None:
            first = lg
        nexts = set(src) if live is None else {src[i + 1] for i in live if i + 1 < len(src)}
        allowed = torch.full_like(lg, float("-inf"))
        allowed[list(nexts | ({NEWLINE} if live is not None else set()))] = 0
        nxt = (lg + allowed).argmax().item()
        if nxt == NEWLINE:
            break
        live = [i for i in (range(len(src)) if live is None else [j + 1 for j in live])
                if i < len(src) and src[i] == nxt]
        out.append(nxt)
    return tok.decode(out).strip(), first


def main(model_dir, data_dir):
    cfg = json.load(open(f"{model_dir}/config.json"))
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{model_dir}/model.safetensors").items()}
    net = DenseNet(W, cfg, board=True)
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tok.no_truncation()
    test = [e for e in map(json.loads, open(f"{data_dir}/qa.jsonl")) if e["split"] == "test"]
    same = right_full = right_cached = 0
    worst, sizes, diffs = 0.0, [], []
    for i, e in enumerate(test):
        _, past = forward(net, passage_ids(tok, e))
        blob = to_board(past)
        sizes.append(len(blob) / past[0][0].shape[1])
        past = from_board(blob, net.L, net.KV, net.Dh)
        got, first = answer_cached(net, tok, e, past)
        full = qa.answer(net, tok, e, copy=True)
        ids, a = qa.encode(tok, e)
        ref = net.forward(torch.tensor([ids[:a]], device=DEV))[0, -1]
        d = (first - ref).abs().max().item()
        worst = max(worst, d)
        diffs.append(d)
        same += got == full
        norm = lambda s: " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())
        right_full += norm(full) == norm(e["answer"])
        right_cached += norm(got) == norm(e["answer"])
        if got != full and same < i + 1 - 0 and i - same < 5:
            print(f"  differs: {e['question']} | full {full!r} | cached {got!r}", flush=True)
    n = len(test)
    print(f"{n} questions: cached answer identical {same} ({same / n:.1%}); exactly right {right_full} "
          f"from the full prompt, {right_cached} from the cache")
    print(f"first answer token logits, max difference {worst:.4f}, median {sorted(diffs)[n // 2]:.4f}; "
          f"cache {sum(sizes) / n:.0f} bytes a token")


if __name__ == "__main__":
    main(*sys.argv[1:3])
