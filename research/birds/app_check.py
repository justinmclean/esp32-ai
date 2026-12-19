"""Check the bird song app on the board against Python, on the same 3 s of audio.

    .venv/bin/python research/birds/app_check.py [--port /dev/cu.usbmodem101] [--model runs/birds/model17.pt] [--experts model17_20]

Sets the board's clock to this Mac's local time, prints the board's window lines for a few
seconds, then asks for a dump of its last window: the audio, the int8 input it gave the
backbone, and its answers (each built-in bird's chance from its expert, then "none": 1 less
the highest chance any expert gave its bird). Python computes train.py's features on that
audio, rounds them the same way, and runs the float backbone and every expert
(runs/birds/qexpert_EXPERTS_<Bird>.pt). Reports how many input values differ, and both sets
of answers. Saves the audio to runs/birds/app_window.wav.
"""
import argparse
import glob
import os
import sys
import time
import wave

import numpy as np
import serial
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402
from app_files import BUILTIN, SHORT  # noqa: E402


def open_port(path):
    p = serial.Serial()
    p.port, p.baudrate, p.timeout = path, 115200, 0.5
    p.dtr = p.rts = False   # leave the boot and reset lines alone
    p.open()
    return p


def read_exact(p, n):
    b = b""
    while len(b) < n:
        b += p.read(n - len(b))
    return b


def mac_chances(f, model, experts):
    """Each expert's chance of its bird for one window's features f [64, 298], float, as trained."""
    ck = torch.load(model, map_location="cpu")
    net = T.Net(len(ck["birds"]), ck.get("width", 1.0), ck.get("top"))
    net.load_state_dict(ck["state"])
    net.eval()
    chance = {}
    with torch.no_grad():
        emb = net.body[:-1](torch.from_numpy(f)[None, None])          # [1, 176, 1, 1]
        for path in sorted(glob.glob(os.path.join(T.RUNS, f"qexpert_{experts}_*.pt"))):
            e = torch.load(path, map_location="cpu")
            w, b = sorted(e["state"].items(), key=lambda kv: kv[0].endswith("bias"))
            chance[e["birds"][0]] = float(F.softmax(F.conv2d(emb, w[1], b[1]).flatten(), 0)[0])
    if not chance:
        sys.exit(f"no experts named {experts} in {T.RUNS}")
    return chance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem101")
    ap.add_argument("--model", default=os.path.join(T.RUNS, "model17.pt"), help="the backbone the board runs")
    ap.add_argument("--experts", default="model17_20", help="the experts' name, as train_experts.py saved them")
    ap.add_argument("--seconds", type=float, default=8)
    a = ap.parse_args()

    p = open_port(a.port)
    local = int(time.time() + time.localtime().tm_gmtoff)
    p.write(f"t {local}\n".encode())
    t0, buf = time.time(), b""
    while time.time() - t0 < a.seconds:
        buf += p.read(4096)
    print(buf.decode(errors="replace").strip())

    p.reset_input_buffer()
    p.write(b"d\n")
    line = b""
    while not line.startswith(b"DUMP"):
        line = p.readline()
        if not line and time.time() - t0 > a.seconds + 15:
            sys.exit("no dump from the board")
    nwin, nin, exp = map(int, line.split()[1:])
    audio = np.frombuffer(read_exact(p, nwin * 2), "<i2")
    q_board = np.frombuffer(read_exact(p, nin), np.int8).reshape(64, -1)
    while not (line := p.readline()).startswith(b"PROBS"):
        pass
    probs_board = np.array(line.split()[1:], float)

    os.makedirs(T.RUNS, exist_ok=True)
    with wave.open(os.path.join(T.RUNS, "app_window.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(T.SR)
        w.writeframes(audio.tobytes())

    T.DEV = "cpu"
    feats = T.Features()
    x = torch.from_numpy(audio.astype(np.float32) / 32768)[None]
    with torch.no_grad():
        f = feats(x)[0, 0].numpy()
    q_py = np.clip(np.rint(f * 2.0 ** -exp), -128, 127).astype(np.int8)
    d = np.abs(q_py.astype(int) - q_board.astype(int))
    print(f"\ninput: {d.size} values, {np.mean(d == 0):.1%} equal, {np.mean(d <= 1):.1%} within 1, largest gap {d.max()}")

    chance = mac_chances(f, a.model, a.experts)
    top = max(chance, key=chance.get)
    mac = list(chance[b] for b in BUILTIN) + [1 - chance[top]]
    names = [SHORT.get(b, b) for b in BUILTIN] + ["none"]
    print(f"Mac (float), {len(chance)} experts: " + (f"{SHORT.get(top, top)} {chance[top]:.2f}" if chance[top] > 0.5 else f"none {1 - chance[top]:.2f}"))
    print("built-in birds and none, board (8-bit) / Mac: " +
          ", ".join(f"{n} {probs_board[i]:.2f}/{mac[i]:.2f}" for i, n in enumerate(names)))


if __name__ == "__main__":
    main()
