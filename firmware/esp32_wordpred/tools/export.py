"""Write a word model (an LSTM over whole words, from the word predictor tests) as one file for
the board's SD card, with every matrix rounded to 8 bits a row at a time.

    python -I tools/export.py MODEL.pt VOCAB.txt EMB HIDDEN OUT_DIR [SPELLING.txt [NAMES.txt]]

SPELLING.txt, such as tools/au_spelling.txt, renames words ("color colour" per line). Where the
new name is already a word of its own, that rarer entry is left nameless (an empty word), which
the board never suggests or matches.

NAMES.txt, such as tools/names.txt, lists people's names, one per line. The board offers a
name only once two of its letters are typed, so names don't crowd the bar before any letter.
A line starting "!" is a word never to show at all, left nameless like the duplicates above.

OUT_DIR/words.bin:
  "WPM2", then int32 V (words, not counting <s> and unknown), E, H
  int32 n, then n bytes: the V words, each ending in a 0 byte; a name starts with a 0x01 byte
  four matrices, each float32 scale per row then int8 rows:
    emb [V+2, E] (also the output layer), w_ih [4H, E], w_hh [4H, H], proj [E, H]
  float32: b_ih [4H], b_hh [4H], proj_b [E], out_b [V+2]
The LSTM's gates are in PyTorch's order: in, forget, cell, out.

OUT_DIR/golden.txt: the top five next words for a few sentence starts, worked out on the Mac
from the rounded weights, to check the board against."""
import struct, sys, numpy as np, torch

pt, vocab_path, E, H, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sd = {k: v.float() for k, v in torch.load(pt, map_location="cpu").items()}
vocab = open(vocab_path).read().split()
names, never = set(), set()
if len(sys.argv) > 7:
    for l in open(sys.argv[7]):
        l = l.strip()
        if not l or l.startswith("#"): continue
        if l.startswith("!"): never.add(l[1:])
        else: names.add(l)
    vocab = ["" if w in never else "\x01" + w if w in names else w for w in vocab]
if len(sys.argv) > 6:
    pos = {w: i for i, w in enumerate(vocab)}
    for l in open(sys.argv[6]):
        if not l.strip() or l.startswith("#"): continue
        a, b = l.split()
        if a not in pos: continue
        if b in pos: vocab[pos[b]] = ""            # the rarer duplicate: hidden
        vocab[pos[a]] = b
V = len(vocab); N = V + 2; BOS, UNK = V, V + 1
idx = {w.lstrip("\x01"): i for i, w in enumerate(vocab) if w}

def round8(t):
    s = t.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    q = (t / s).round().clamp(-127, 127)
    return s.squeeze(1), q.to(torch.int8), q * s

mats = {}
with open(f"{out}/words.bin", "wb") as f:
    f.write(b"WPM2" + struct.pack("<3i", V, E, H))
    words = b"".join(w.encode() + b"\0" for w in vocab)
    f.write(struct.pack("<i", len(words)) + words)
    for key, name in (("emb.weight", "emb"), ("rnn.weight_ih_l0", "w_ih"),
                      ("rnn.weight_hh_l0", "w_hh"), ("proj.weight", "proj")):
        s, q, r = round8(sd[key])
        f.write(s.numpy().astype("<f4").tobytes() + q.numpy().tobytes())
        mats[name] = r
    for key in ("rnn.bias_ih_l0", "rnn.bias_hh_l0", "proj.bias", "bias"):
        f.write(sd[key].numpy().astype("<f4").tobytes())

def top5(words):
    h, c = torch.zeros(H), torch.zeros(H)
    for w in [BOS] + [idx.get(x, UNK) for x in words]:
        g = mats["w_ih"] @ mats["emb"][w] + sd["rnn.bias_ih_l0"] + mats["w_hh"] @ h + sd["rnn.bias_hh_l0"]
        i, fg, gg, o = g.chunk(4)
        c = torch.sigmoid(fg) * c + torch.sigmoid(i) * torch.tanh(gg)
        h = torch.sigmoid(o) * torch.tanh(c)
    logits = (mats["emb"] @ (mats["proj"] @ h + sd["proj.bias"]) + sd["bias"])[:V]
    logits[[j for j, w in enumerate(vocab) if not w or w[0] == "\x01"]] = -1e9   # before a letter: no names
    return [vocab[j] for j in torch.topk(logits, 5).indices]

starts = ["", "how are", "i just graduated college and i'm", "do you want to", "thank you so",
          "what are you", "i don't know what", "can i", "i called my", "what's your favourite",
          "i'm going travelling", "let me apologise"]
with open(f"{out}/golden.txt", "w") as f:
    for s in starts:
        f.write(f"{s}|{' '.join(top5(s.split()))}\n")
print(open(f"{out}/golden.txt").read(), end="")
