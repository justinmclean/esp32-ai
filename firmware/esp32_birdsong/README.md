# Bird song spotter for the M5Stack CoreS3

The CoreS3 listens through its built-in microphone, names the bird it hears every 1.5 s, and logs calls and bouts to the SD card. It knows 20 Sydney birds: Laughing Kookaburra, Australian Magpie, Noisy Miner, Galah, Sulphur-crested Cockatoo, Pied Currawong, Eastern Whipbird, Magpie-lark, Australian Raven, Pacific Koel, Red Wattlebird, Superb Fairywren, Grey Butcherbird, Crimson Rosella, Masked Lapwing, Silvereye, Noisy Friarbird, Willie Wagtail, Little Wattlebird and Australian King Parrot. Everything runs on the board, with no Wi-Fi.

The model is split in two so birds can be added without reflashing:

- a **backbone** turns 3 s of sound into 176 numbers, once per window;
- **experts**, one per bird, turn those numbers into "this bird" or "none". All 20 are built in; more can be added on the SD card. Every expert runs on every window, and the most confident bird wins.

## What you see

The main page shows the bird heard now or last: a 140 px picture with its name, "Hearing now" with a confidence bar or "Heard HH:MM", and its calls and bouts today. Underneath are today's totals, a mic level bar, SD card status and the time. Tap the screen for today's counts for every bird, birds heard today first. Counts are reloaded from the SD card after a restart and reset at midnight.

## The log

Two files at the top of the SD card:

| File | One line per | Columns |
|---|---|---|
| `calls.csv` | call: windows naming the same bird at 0.6 or more, at least 2 in a row | start, bird, seconds, highest confidence |
| `bouts.csv` | bout: one bird's calls less than 30 s apart, written once 30 s pass with no call | start, bird, seconds, number of calls |

A lone window isn't logged: one window by itself is more often a mistake. Neither file tells individual birds apart; five currawongs calling once look like one calling five times.

The clock is the CoreS3's real-time clock, set over USB (see Serial below).

## Build

The model and picture files are generated, and git ignores them, so make them first. From the repo root, with a trained model (see Training below):

```bash
.venv/bin/python research/birds/app_files.py runs/birds/split17 --experts
```

```bash
uv run --no-project --with pillow python research/birds/app_images.py
```

`app_files.py` copies the backbone and the 20 experts to `generated/`, and writes `generated/experts.h` (which lists them) and `generated/mel.h` (the mel filterbank and the birds' short names). `app_images.py` writes the thumbnails in `generated/images.h` and the pictures in `generated/sd/birds/pics/`. Then:

```bash
cd firmware/esp32_birdsong && pio run
```

## Install

```bash
pio run -t upload
```

Copy `generated/sd/birds` to the SD card as `/birds`, for the pictures. A `/birds/experts` folder on the card adds birds; leave it out unless you add some, since an expert for a built-in bird loads a second time. After a new backbone, replace any experts on the card too: experts from another backbone load without complaint but give wrong answers. The app runs without the card, but then shows no pictures and keeps no log.

## Serial

USB at 115200 baud. The app prints `READY` with the number of experts and birds, then a `W` line per window (seconds since start, the answer, its confidence, and the time spent on features and the model), and a `LOG` line for each line written to the card.

| Command | Effect |
|---|---|
| `t <seconds>` | Set the clock: local time as seconds since 1970 |
| `d` | Dump the last window: the audio, the model's 8-bit input and its answer |
| `s` | Screenshot: the screen's pixels |
| `l` | Switch between the main page and the list, as a tap does |

`research/birds/app_check.py` sets the clock and checks the board's spectrogram and answer against Python on the same audio.

## Adding birds

To add a bird without reflashing, put its expert on the SD card: at start-up the app loads every expert in `/birds/experts`. An expert is two files with the same name:

- `NAME.espdl`, the expert, exported for this backbone;
- `NAME.txt`, its answers, one per line, with `none` last.

The pictures are `/birds/pics/<name>.jpg`, named as the `.txt` names the bird. The app checks each expert's input and output sizes and skips any that don't fit, with an `ERR expert` line on serial. It can't tell which backbone an expert was trained on. It has room for 32 experts and 64 birds.

To make one: label and cut its recordings (see Training), train its expert with `train_experts.py`, export it with `export_experts.py`, and run `app_files.py --experts`. Experts for birds outside `app_files.py`'s `BUILTIN` list go to `generated/sd/birds/experts/` for the card. To build a bird in instead, add it to `BUILTIN` and to `app_images.py`'s lists, with a picture, and rebuild.

An expert must be trained on the backbone it runs with. A retrained backbone needs every expert retrained too.

## Training

Everything is in [research/birds](../../research/birds). There are three Python environments:

- the repo's `.venv`, for training and the scripts that talk to the board;
- a BirdNET environment, for labelling: `uv venv -p python3.12 bn && uv pip install -p bn/bin/python birdnet==1.7.0` (the model, about 350 MB, downloads on first use);
- ESP-PPQ for the export: the repo's `espdl` extra, `uv sync --extra espdl`.

The steps, for the original 8 birds:

1. **Download recordings** from xeno-canto (needs a free API key in `~/.xeno-canto-key`):
   ```bash
   python3 -I research/birds/download.py data/birds/xc "Laughing Kookaburra=Dacelo novaeguineae" "Australian Magpie=Gymnorhina tibicen" ...
   ```
   About 1.4 GB for the 8 birds.
2. **Label every 3 s window with BirdNET**, one bird at a time, against all the birds in the set:
   ```bash
   bn/bin/python -I research/birds/pick.py data/birds/scores/Galah.csv data/birds/xc/Galah/*.mp3
   ```
   BirdNET can't read about 6% of the files; they are listed in a `.skipped.txt` and left out.
3. **Download [ESC-50](https://github.com/karolpiczak/ESC-50)**, 2,000 everyday sounds, for "none" (CC BY-NC 3.0, about 850 MB unpacked), and label it with `pick.py` too, so clips with a bird in them are left out.
4. **Cut training windows**: a window is its recording's bird if BirdNET gives that bird 0.5 or more and no other bird 0.5, and "none" if no bird reaches 0.05:
   ```bash
   .venv/bin/python -I research/birds/prepare.py data/birds/scores/{Laughing_Kookaburra,Australian_Magpie,Noisy_Miner,Galah,Sulphur-crested_Cockatoo,Pied_Currawong,Eastern_Whipbird,Magpie-lark}.csv --esc50 data/noise/ESC-50-master data/birds/scores/esc50.csv
   ```
5. **Train the backbone**: about 15 minutes on an Apple Silicon Mac for the 8 birds.
   ```bash
   .venv/bin/python research/birds/train.py --width 2 --top 176 --save model4.pt
   ```
6. **Add birds**: download each set of new birds into its own folder, label them with `pick.py --new` (or `--new4`, `--new5`, `--new6`, which add each set to the birds scored), and cut them with `prepare.py --xc <folder> --out <folder>`, here `data/birds/new` and `data/birds/new4`.
7. **Train one expert per bird** on that backbone, in seconds each after one pass of the backbone over the training windows:
   ```bash
   .venv/bin/python research/birds/train_experts.py runs/birds/model4.pt data/birds/new,data/birds/new4 model4_14
   ```
8. **Export** the backbone and the experts to 8-bit ESP-DL. It checks the 8-bit backbone and experts against float on test windows from every bird:
   ```bash
   .venv/bin/python research/birds/export_experts.py runs/birds/model4.pt model4_14 runs/birds/split
   ```

The board runs the 17-bird backbone, `model17.pt`, trained with `--birds` and `--extra` for sets 2 to 4, with 20 experts (`model17_20`) exported to `runs/birds/split17`. The 8-bit export agrees with float on 91.3% of 1,000 test windows: 76.0% right against 78.1%.

The test set is every recording by one recordist in five (chosen by a hash of the name), so tests measure recordists the model never heard. ESC-50's fold 1 is the test noise.

To bring added birds into the backbone, retrain it with `train.py --birds "..." --extra <folder>` (34 minutes for 17 birds on an Apple Silicon Mac, about 3 minutes more per bird), then train and export every expert again on it.

`stream_test.py` tests a backbone and experts the way the app runs: whole test recordings, a window every 1.5 s, calls of 2 windows or more, and false alarms per hour of background.

## Measured

| | |
|---|---|
| Model | 95,513 parameters, 22.1 M multiply-adds per window, 109 KB at 8 bits |
| Time per window, one core | spectrogram 145 ms, model 61 ms; a window every 1.5 s |
| Accuracy, held-out recordists | 90.9% (float); 6.0% of background windows named as a bird |
| Board against Python, same audio | all 19,072 input values equal or within 1; same answer |
| 16 held-out 12 s clips from a speaker | 14 of 16 found; with the 2-window rule, 12 found and 2 wrong calls |
| Each added expert on the board | about 0.1 ms per window, 3.6 KB of memory |

Real birds outdoors are untested. Added birds tested on the Mac only:

- **Experts on the 8-bird backbone**: 3 new birds found 67% of their calls, against 69% for the original 8, but false alarms rose from 7 to 18 calls in the test.
- **A backbone trained on more birds** gives better experts for birds it has heard, and somewhat fewer false alarms for birds it hasn't. Details in the plan.

## Licences

- **Recordings** are from [xeno-canto](https://xeno-canto.org), each under its own Creative Commons licence, many No Derivatives or Non-Commercial. They are used for training only and never published; `download.py` writes each file's recordist, licence and link to `credits.csv`.
- **ESC-50** is CC BY-NC 3.0.
- **Trained weights** follow the recordings' Non-Commercial terms: non-commercial use only, with the credits.
- **Pictures** are from Wikimedia Commons, public domain, CC0 or CC BY. The sources and credits are in [IMAGES.md](IMAGES.md).

## Files

| File | What it does |
|---|---|
| `src/main.cpp` | Mic, spectrogram, backbone and experts, calls and bouts, screen, SD card and serial |
| `src/dl_ops.cpp` | Links in only the 3 ESP-DL operators the model uses (Conv, Relu, GlobalAveragePool), which keeps the app small |
| `platformio.ini` | Build settings; embeds `generated/backbone.espdl` and `generated/expert.espdl` |
| `IMAGES.md` | Picture sources and credits |
| `generated/` | Made by `app_files.py` and `app_images.py`; not in git |
