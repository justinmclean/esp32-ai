"""Write a LoRA add-on for the board, and what the board should get from it.

    python -I research/animals/lora_export.py artifacts/tinymoe lora_qa_r8 dense-w1-10k-lr

Reads OUT/lora.safetensors and lora.json (lora.py writes them) and writes, into the same folder:

  lora.bin          the add-on in runtime/moe.h's LoRA layout: A and B as int8 rows, one float
                    scale a row (as lora.py --score-lora --lora-bits 8 scores it)
  lora_golden.bin   the base export's golden tokens (EXPORT/golden.bin) through the rounded
                    model with and without the add-on: T, V, the T ids, then T x V logits
                    without and T x V with, for runtime/host_verify/lora_verify.c

EXPORT is the base model's export.py folder (core.bin), which must be the LoRA's base.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
from finetune import DEV  # noqa: E402
from dense import DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from lora import LoraNet, TARGETS  # noqa: E402


def int8_rows(m):
    """Codes (int8) and scales (float) with code x scale = lora.round_rows(m, 8)."""
    scale = m.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return (m / scale).round().clamp(-127, 127).to(torch.int8), scale.squeeze(1)


def pad4(b):
    return b + bytes(-len(b) % 4)


@torch.no_grad()
def main(art, lora_dir, export):
    meta = json.load(open(f"{art}/{lora_dir}/lora.json"))
    cfg = json.load(open(f"{art}/{meta['base']}/config.json"))
    L = load_safetensors(f"{art}/{lora_dir}/lora.safetensors")
    rank, layers = meta["rank"], cfg["num_hidden_layers"]
    assert tuple(meta["targets"]) == TARGETS

    out = struct.pack("<4s5If", b"TLRA", 1, rank, layers, len(TARGETS), 8, meta["scale"])
    A, B = {}, {}
    for l in range(layers):
        for t in TARGETS:
            name = f"model.layers.{l}.{t}.weight"
            qa, sa = int8_rows(L[name + ".lora_A"].float())
            qb, sb = int8_rows(L[name + ".lora_B"].float())
            A[name] = (qa.float() * sa[:, None]).to(DEV)
            B[name] = (qb.float() * sb[:, None]).to(DEV)
            out = pad4(out) + qa.numpy().tobytes()
            out = pad4(out) + sa.numpy().astype("<f4").tobytes() + qb.numpy().tobytes()
            out = pad4(out) + sb.numpy().astype("<f4").tobytes()
    open(f"{art}/{lora_dir}/lora.bin", "wb").write(out)

    g = open(f"{art}/{export}/golden.bin", "rb").read()
    T, V, _ = struct.unpack("<3I", g[:12])
    ids = list(struct.unpack(f"<{T}i", g[12:12 + 4 * T]))
    want = torch.from_numpy(np.frombuffer(g, "<f4", T * V, 12 + 4 * T).reshape(T, V).copy())

    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{art}/{meta['base']}/model.safetensors").items()}
    x = torch.tensor([ids], device=DEV)
    base = DenseNet(W, cfg, board=True).forward(x)[0].float().cpu()
    with_lora = LoraNet(W, cfg, A, B, meta["scale"]).forward(x)[0].float().cpu()
    # The base here and export.py's golden come from different code; they must still agree,
    # or EXPORT isn't this LoRA's base.
    d = (base - want).abs().max().item()
    agree = (base.argmax(-1) == want.argmax(-1)).float().mean().item()
    print(f"base vs {export}/golden.bin: largest logit difference {d:.3f}, same top token {agree:.0%}")
    moved = (with_lora - base).abs().max().item()
    print(f"the add-on moves logits by up to {moved:.2f}; lora.bin {len(out):,} bytes")
    with open(f"{art}/{lora_dir}/lora_golden.bin", "wb") as f:
        f.write(struct.pack("<2I", T, V) + struct.pack(f"<{T}i", *ids))
        f.write(base.numpy().astype("<f4").tobytes())
        f.write(with_lora.numpy().astype("<f4").tobytes())


if __name__ == "__main__":
    main(*sys.argv[1:4])
