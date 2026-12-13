"""Passage caches for the board, and the answers the Mac gives from them, to check the board's
answers against.

    python -I research/animals/board_cache.py artifacts/tinymoe/hf_qa_w1_more artifacts/animals_more OUT [N] [RATED]
(RATED: familiar/rated.json, for the well-known animals instead of N held-out passages)

Takes the first N (default 10) held-out passages that have questions, and for each writes:
  pK.kv   the attention cache after "<s>{title}: {passage}\\n", in the board's layout
          (cache.to_board: k codes, v codes, k scales, v scales)
  pK.ids  int32s: P, the P passage ids (with <s>), S, the S ids copy-only answers may use
and for each of the passage's own questions J (from qa.jsonl):
  pKqJ.kv   the cache of every question token but the last, after the passage
  pKqJ.ids  int32: Q, the Q question ids (the board runs the last one itself)
qa.txt, the animals and questions for the board's touch screen, and expected.jsonl: one
line per question, with the passage and question numbers, the
question's ids, and the Mac's copy-only answer from the cache.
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
from qa import DEV, DenseNet  # noqa: E402
from mixtral import load_safetensors  # noqa: E402

GROUPS = {"Bird", "Mammal", "Insect", "Reptile", "Marsupial", "Primate"}   # not animals to ask about


def pick_familiar(data_dir, rated_path, max_q=5):
    """The game's animals: those rated 3 (a 10-year-old knows it) in rated_path, less broad
    groups, one per display name. Each gets its passage with the most questions, up to max_q
    of them. Returns [(passage id, display name, [questions])]."""
    rated = {r["title"]: r for r in json.load(open(rated_path))}
    by_pid = {}
    for e in map(json.loads, open(f"{data_dir}/qa.jsonl")):
        by_pid.setdefault(e["id"], []).append(e)
    best = {}
    for pid, qs in by_pid.items():
        r = rated.get(qs[0]["title"])
        if not r or r["score"] != 3 or r["name"] in GROUPS:
            continue
        if r["name"] not in best or len(qs) > len(best[r["name"]][2]):
            best[r["name"]] = (pid, r["name"], qs)
    return [(pid, name, qs[:max_q]) for pid, name, qs in sorted(best.values(), key=lambda b: b[1])]


def main(model_dir, data_dir, out, n=10, rated=None):
    """n held-out passages with their own questions, or with rated (familiar/rated.json) the
    well-known animals, one passage each."""
    n = int(n)
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(f"{model_dir}/config.json"))
    W = {k: v.to(DEV).float() for k, v in load_safetensors(f"{model_dir}/model.safetensors").items()}
    net = DenseNet(W, cfg, board=True)
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tok.no_truncation()
    if rated:
        chosen = pick_familiar(data_dir, rated)
    else:
        test = [e for e in map(json.loads, open(f"{data_dir}/qa.jsonl")) if e["split"] == "test"]
        order = []
        for e in test:
            if e["id"] not in order:
                order.append(e["id"])
        chosen = [(pid, None, [e for e in test if e["id"] == pid]) for pid in order[:n]]
    order = [c[0] for c in chosen]
    rows = []
    for k, (pid, name, qs) in enumerate(chosen):
        ids = cache.passage_ids(tok, qs[0])
        src = tok.encode(f"{qs[0]['title']}: {qs[0]['passage']}", add_special_tokens=False).ids
        _, past = cache.forward(net, ids)
        open(f"{out}/p{k}.kv", "wb").write(cache.to_board(past))
        open(f"{out}/p{k}.ids", "wb").write(struct.pack(f"<i{len(ids)}ii{len(src)}i", len(ids), *ids, len(src), *src))
        # Each of the passage's own questions: the cache of every question token but the
        # last, after the passage, so the board only has to run the last one before answering.
        for j, e in enumerate(qs):
            q = cache.question_ids(tok, e)
            _, both = cache.forward(net, q[:-1], past)
            kv = cache.to_board([tuple(t[:, len(ids):] for t in layer) for layer in both])
            open(f"{out}/p{k}q{j}.kv", "wb").write(kv)
            open(f"{out}/p{k}q{j}.ids", "wb").write(struct.pack(f"<i{len(q)}i", len(q), *q))
            got, _ = cache.answer_cached(net, tok, e, past)
            rows.append({"p": k, "t": j, "title": e["title"], "name": name or e["title"].split(" (")[0],
                         "question": e["question"], "want": e["answer"], "q_ids": q, "mac": got})
            print(f"p{k} q{j} {e['title']} | {e['question']} | want {e['answer']!r} | mac {got!r}", flush=True)
    with open(f"{out}/expected.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_index(out, rows)
    print(f"{len(order)} passages, {len(rows)} questions in {out}")


def write_index(out, rows):
    """qa.txt, for the board's touch screen: one line per question, "K<tab>J<tab>animal<tab>
    question", the animal without "(genus)" and the like. ASCII only: the screen font is."""
    with open(f"{out}/qa.txt", "w", encoding="ascii", errors="replace") as f:
        for r in rows:
            name = r.get("name") or r["title"].split(" (")[0]
            f.write(f"{r['p']}\t{r['t']}\t{name}\t{r['question']}\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
