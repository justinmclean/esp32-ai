"""Train the bird song spotter's small CNN on the windows prepare.py cut.

    .venv/bin/python research/birds/train.py [--epochs 40] [--data data/birds] [--birds "Laughing Kookaburra,Australian Magpie"]

An added expert, trained the same way with the backbone fixed (only the last layer learns):
    .venv/bin/python research/birds/train.py --frozen runs/birds/model4.pt --extra data/birds/new \
        --birds "Australian Raven,Pacific Koel,Red Wattlebird" --save expert3.pt

9 answers: the 8 birds and "none". Test recordings are those of one recordist in five
(chosen by a hash of the name), so the test measures recordists the model never heard.
Input: 3 s at 24 kHz -> 64 log-mel bands (data/birds/mel.npy, librosa's filterbank,
512-point FFT, 240-sample hop) -> 64 x 298. Built only from layers ESP-DL runs (src/espdl.py).

Training audio is made more like the board's:
- background mixed in from "none" windows and from the board's own outdoor recording;
- the top of the spectrum cut by 0 to 25 dB above 7 kHz, the range the board's mic was
  measured to lose there (research/birds/mic_test.py, 10 December).
"""
import argparse
import csv
import hashlib
import os
import sys
import time
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from espdl import Conv, macs  # noqa: E402

BIRDS = ["Laughing Kookaburra", "Australian Magpie", "Noisy Miner", "Galah",
         "Sulphur-crested Cockatoo", "Pied Currawong", "Eastern Whipbird", "Magpie-lark", "none"]
SR, N_FFT, HOP = 24000, 512, 240
DATA = os.path.expanduser("~/dev/esp32-ai/data/birds")
RUNS = os.path.expanduser("~/dev/esp32-ai/runs/birds")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def block(cin, cout, stride):
    """Depthwise 3x3 then pointwise 1x1, each with batch norm and ReLU."""
    return nn.Sequential(Conv(cin, cin, 3, stride=stride, padding=1, groups=cin), nn.BatchNorm2d(cin), nn.ReLU(),
                         Conv(cin, cout, 1), nn.BatchNorm2d(cout), nn.ReLU())


class Net(nn.Module):
    def __init__(self, n=len(BIRDS), width=1.0, top=None):
        super().__init__()
        c1, c2, c3, c4 = (int(round(c * width / 8)) * 8 for c in (16, 32, 64, 96))   # channels, multiples of 8
        c4 = top or c4   # last stage's channels: its c4 x c4 1x1 weights must fit the 32 KB data cache
        self.body = nn.Sequential(
            Conv(1, c1, 3, stride=2, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
            block(c1, c2, 2), block(c2, c2, 1),
            block(c2, c3, 2), block(c3, c3, 1),
            block(c3, c4, 2), block(c4, c4, 1),
            nn.AdaptiveAvgPool2d(1), Conv(c4, n, 1))

    def forward(self, x):
        return self.body(x).flatten(1)


class Features(nn.Module):
    """int16 audio [B, 72000] -> normalised log-mel [B, 1, 64, 298]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.from_numpy(np.load(os.path.join(DATA, "mel.npy"))))
        self.register_buffer("win", torch.hann_window(N_FFT))
        hz = np.fft.rfftfreq(N_FFT, 1 / SR)
        m = self.mel.numpy()
        centre = (m * hz).sum(1) / m.sum(1)                        # each band's centre in Hz
        self.register_buffer("top", torch.tensor(np.clip((centre - 7000) / 5000, 0, 1), dtype=torch.float32))

    def forward(self, x, tilt_db=None):
        s = torch.stft(x, N_FFT, HOP, window=self.win, center=False, return_complex=True).abs() ** 2
        m = self.mel @ s                                           # [B, 64, T]
        if tilt_db is not None:                                    # board mic: cut above 7 kHz
            m = m * 10 ** (-tilt_db[:, None, None] * self.top[None, :, None] / 10)
        db = 10 * torch.log10(m + 1e-6)
        db = db - db.mean(dim=(1, 2), keepdim=True)                # gain does not matter
        return (db / 20).unsqueeze(1)


def recordist_test(name):
    if name.startswith("esc50 fold "):                             # ESC-50: its own fold 1 is the test
        return name == "esc50 fold 1"
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0


def board_clip(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--save", default="model.pt", help="file name in runs/birds")
    ap.add_argument("--data", default=DATA, help="folder with windows.npy and windows.csv")
    ap.add_argument("--none-share", type=float, default=0.4, help="share of each batch that is \"none\" (1/9 = all answers equal)")
    ap.add_argument("--width", type=float, default=1.0, help="channel multiplier (1 = 16/32/64/96)")
    ap.add_argument("--top", type=int, help="channels in the last stage (default: 96 x width)")
    ap.add_argument("--birds", help="comma-separated subset of the 8 birds; 'none' is always added; the other birds' windows are left out")
    ap.add_argument("--frozen", help="a trained model: keep its backbone fixed and train only the last layer, "
                    "as an added expert; every bird not in --birds counts as none")
    ap.add_argument("--extra", action="append", default=[], help="another folder of windows to add (repeatable)")
    a = ap.parse_args()
    if a.frozen:
        fz = torch.load(a.frozen, map_location="cpu")
        a.width, a.top = fz.get("width", 1.0), fz.get("top")
    global BIRDS
    if a.birds:
        BIRDS = [b.strip() for b in a.birds.split(",")] + ["none"]
    torch.manual_seed(0)
    np.random.seed(0)

    rows, Xs = [], []
    for d in [a.data] + a.extra:
        rs = list(csv.DictReader(open(os.path.join(d, "windows.csv"))))
        if a.frozen:                                               # an expert: other birds are its "none"
            for r in rs:
                r["was"] = r["label"]
                if r["label"] not in BIRDS:
                    r["label"] = "none"
        keep = np.array([r["label"] in BIRDS for r in rs])         # with --birds, the others' windows are left out
        rows += [r for r, k in zip(rs, keep) if k]
        Xs.append(np.load(os.path.join(d, "windows.npy"))[keep])
    X = torch.from_numpy(np.concatenate(Xs).astype(np.float32) / 32768)
    del Xs
    y = torch.tensor([BIRDS.index(r["label"]) for r in rows])
    test = torch.tensor([recordist_test(r["recordist"]) for r in rows])
    tr, te = (~test).nonzero().squeeze(1), test.nonzero().squeeze(1)
    print(f"{len(rows)} windows: {len(tr)} train, {len(te)} test ({test.float().mean():.0%})")
    for i, b in enumerate(BIRDS):
        print(f"  {b:26s} train {(y[tr] == i).sum():5d}  test {(y[te] == i).sum():5d}")

    # Background for mixing: "none" windows from training recordists, and the board's outdoor minute.
    true_bg = torch.tensor([r.get("was", r["label"]) == "none" for r in rows])   # background only, never a bird
    bg = X[tr[true_bg[tr]]]
    board = board_clip(os.path.join(RUNS, "currawong-1.wav")).astype(np.float32) / 32768
    outdoor = torch.from_numpy(board[45 * SR:])                   # wind and distant traffic
    feats = Features().to(DEV)

    net = Net(len(BIRDS), a.width, a.top).to(DEV)
    if a.frozen:                                                   # the backbone from --frozen, fixed
        st = {k: v for k, v in fz["state"].items() if not k.startswith(f"body.{len(net.body) - 1}.")}
        net.load_state_dict(st, strict=False)
        for q in net.body[:-1].parameters():
            q.requires_grad = False

    def fix_backbone():                                            # batch norm keeps model4's statistics
        if a.frozen:
            net.body[:-1].eval()
    fix_backbone()
    n_par = sum(p.numel() for p in net.parameters())
    print(f"model: {n_par:,} parameters, {macs(Net(len(BIRDS), a.width, a.top), [1, 1, 64, 298]) / 1e6:.1f} M multiply-adds per window")

    # Batches: "none" makes up --none-share of them, the birds share the rest equally.
    counts = torch.bincount(y[tr], minlength=len(BIRDS)).float()
    share = torch.full((len(BIRDS),), (1 - a.none_share) / (len(BIRDS) - 1))
    share[BIRDS.index("none")] = a.none_share
    w = share / counts
    sampler = torch.utils.data.WeightedRandomSampler(w[y[tr]], num_samples=len(tr), replacement=True)
    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * (len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

    def augment(xb):
        B = len(xb)
        xb = torch.roll(xb, int(np.random.randint(-SR // 2, SR // 2)), dims=1)
        mix = torch.rand(B) < 0.7
        noise = bg[torch.randint(len(bg), (B,))]
        snr = torch.empty(B).uniform_(0, 20)
        p_sig = xb.pow(2).mean(1).clamp(min=1e-10)
        p_noise = noise.pow(2).mean(1).clamp(min=1e-10)
        xb = xb + mix[:, None] * noise * torch.sqrt(p_sig / p_noise / 10 ** (snr / 10))[:, None]
        out = torch.rand(B) < 0.3                                  # the board's own outdoor noise
        st = torch.randint(len(outdoor) - xb.shape[1], (B,))
        on = torch.stack([outdoor[s:s + xb.shape[1]] for s in st])
        snr2 = torch.empty(B).uniform_(0, 20)
        p_on = on.pow(2).mean(1).clamp(min=1e-10)
        xb = xb + out[:, None] * on * torch.sqrt(p_sig / p_on / 10 ** (snr2 / 10))[:, None]
        return xb

    def evaluate(idx):
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                preds.append(net(feats(X[idx[i:i + 512]].to(DEV))).argmax(1).cpu())
        net.train()
        fix_backbone()
        return torch.cat(preds)

    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        order = tr[torch.tensor(list(sampler))]
        tot = 0.0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            b = order[i:i + a.batch]
            xb = augment(X[b]).to(DEV)
            tilt = (torch.rand(len(b), device=DEV) < 0.5) * torch.empty(len(b), device=DEV).uniform_(0, 25)
            loss = F.cross_entropy(net(feats(xb, tilt)), y[b].to(DEV), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        if ep == 0:
            print(f"first epoch: {time.time() - t0:.1f} s", flush=True)
        if ep % 5 == 4 or ep == a.epochs - 1:
            p = evaluate(te)
            print(f"epoch {ep + 1:3d}  loss {tot / (len(order) // a.batch):.3f}  test accuracy "
                  f"{(p == y[te]).float().mean():.1%}  ({time.time() - t0:.0f} s)", flush=True)

    p = evaluate(te)
    yt = y[te]
    print("\nPer answer, on test recordists (recall = share of that bird's windows named correctly):")
    conf = torch.zeros(len(BIRDS), len(BIRDS), dtype=torch.long)
    for t, q in zip(yt, p):
        conf[t, q] += 1
    for i, b in enumerate(BIRDS):
        n = conf[i].sum().item()
        prec = conf[i, i].item() / max(conf[:, i].sum().item(), 1)
        print(f"  {b:26s} recall {conf[i, i].item() / max(n, 1):6.1%}  precision {prec:6.1%}  ({n} windows)")
    print("\nConfusion (rows: true, columns: predicted):")
    print("  " + " ".join(f"{b[:5]:>5s}" for b in BIRDS))
    for i, b in enumerate(BIRDS):
        print("  " + " ".join(f"{v:5d}" for v in conf[i].tolist()) + f"  {b}")

    os.makedirs(RUNS, exist_ok=True)
    torch.save(dict(state=net.state_dict(), birds=BIRDS, width=a.width, top=a.top, frozen=a.frozen), os.path.join(RUNS, a.save))

    # The board's own recording: the currawong called at about 19.5 to 22.5 s (BirdNET 0.78).
    net.eval()
    starts = np.arange(0, len(board) / SR - 3 + 1e-9, 1.5)
    xb = torch.stack([torch.from_numpy(board[int(s * SR):int(s * SR) + 3 * SR]) for s in starts]).to(DEV)
    with torch.no_grad():
        pr = F.softmax(net(feats(xb)), 1).cpu()
    print("\nBoard recording (currawong-1.wav), top answer per 3 s window:")
    for s, q in zip(starts, pr):
        k = q.argmax().item()
        cw = f"   currawong {q[BIRDS.index('Pied Currawong')]:.2f}" if "Pied Currawong" in BIRDS else ""
        print(f"  {s:5.1f} s  {BIRDS[k]:26s} {q[k]:.2f}{cw}")


if __name__ == "__main__":
    main()
