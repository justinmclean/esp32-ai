"""Passages for checking a LoRA add-on on the board, and the answers the Mac gives with and
without it.

    python -I research/animals/lora_board.py artifacts/tinymoe lora_qa_r8 artifacts/animals_more OUT [N]

Takes the first N (default 4) held-out passages that have questions, and writes pK.ids for
each (board_cache.py's layout: the passage ids with <s>, then the ids copy-only answers may
use), qa.txt for the touch screen, and expected.jsonl: per question, the copy-only answer from
the base model and from the base with the add-on (rounded to 8 bits, as lora.bin has it), both
with the passage worked out in full, as the board's "qafull K question" does.
"""
import json
import os
import struct
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tinymoe"))
import cache  # noqa: E402
from board_cache import write_index  # noqa: E402
from finetune import DEV  # noqa: E402
from dense import DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402
from lora import LoraNet  # noqa: E402
from lora_export import int8_rows  # noqa: E402


@torch.no_grad()
def main(art, lora_dir, data_dir, out, n=4):
    n = int(n)
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(f"{art}/{lora_dir}/lora.json"))
    model_dir = f"{art}/{meta['base']}"
    cfg = json.load(open(f"{model_dir}/config.json"))
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{model_dir}/model.safetensors").items()}
    L = load_safetensors(f"{art}/{lora_dir}/lora.safetensors")
    A, B = {}, {}
    for k, v in L.items():
        q, s = int8_rows(v.float())
        (A if k.endswith(".lora_A") else B)[k[:-7]] = (q.float() * s[:, None]).to(DEV)
    nets = {"base": DenseNet(W, cfg, board=True), "lora": LoraNet(W, cfg, A, B, meta["scale"])}
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tok.no_truncation()

    test = [e for e in map(json.loads, open(f"{data_dir}/qa.jsonl")) if e["split"] == "test"]
    order = []
    for e in test:
        if e["id"] not in order:
            order.append(e["id"])
    rows = []
    for k, pid in enumerate(order[:n]):
        qs = [e for e in test if e["id"] == pid]
        ids = cache.passage_ids(tok, qs[0])
        src = tok.encode(f"{qs[0]['title']}: {qs[0]['passage']}", add_special_tokens=False).ids
        open(f"{out}/p{k}.ids", "wb").write(struct.pack(f"<i{len(ids)}ii{len(src)}i", len(ids), *ids, len(src), *src))
        past = {name: cache.forward(net, ids)[1] for name, net in nets.items()}
        for j, e in enumerate(qs):
            got = {name: cache.answer_cached(net, tok, e, past[name])[0] for name, net in nets.items()}
            rows.append({"p": k, "t": j, "title": e["title"], "question": e["question"], "want": e["answer"],
                         "mac_base": got["base"], "mac_lora": got["lora"]})
            print(f"p{k} q{j} {e['title']} | {e['question']} | want {e['answer']!r} | base {got['base']!r} | "
                  f"lora {got['lora']!r}", flush=True)
    with open(f"{out}/expected.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_index(out, rows)
    print(f"{n} passages, {len(rows)} questions in {out}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
