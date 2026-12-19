"""Score every 3 s window (1.5 s hop) of each recording with BirdNET 3.0, limited to the 8 birds.

    <birdnet venv>/bin/python -I research/birds/pick.py out.csv file1.mp3 file2.mp3 ...
    <birdnet venv>/bin/python -I research/birds/pick.py --new out.csv file1.mp3 ...   (11 birds: the 8 and NEW)
    <birdnet venv>/bin/python -I research/birds/pick.py --new4 out.csv file1.mp3 ...  (14 birds: the 11 and NEW4)
    <birdnet venv>/bin/python -I research/birds/pick.py --new5 out.csv file1.mp3 ...  (17 birds: the 14 and NEW5)
    <birdnet venv>/bin/python -I research/birds/pick.py --new6 out.csv file1.mp3 ...  (20 birds: the 17 and NEW6)

Scores file by file: BirdNET 3.0 (birdnet 1.7.0) fails on about 6% of xeno-canto files with
"invalid number of data points (0)", and one failure cancels a whole batch. Failed files are
listed in out.skipped.txt and left out; the files scored are in out.files.txt.
"""
import sys
import time

import birdnet
import pandas as pd

SP = ["Dacelo novaeguineae_Laughing Kookaburra", "Gymnorhina tibicen_Australian Magpie", "Manorina melanocephala_Noisy Miner",
      "Eolophus roseicapilla_Galah", "Cacatua galerita_Sulphur-crested Cockatoo", "Strepera graculina_Pied Currawong",
      "Psophodes olivaceus_Eastern Whipbird", "Grallina cyanoleuca_Magpie-lark"]
NEW = ["Anthochaera carunculata_Red Wattlebird", "Eudynamys orientalis_Pacific Koel", "Corvus coronoides_Australian Raven"]   # expert test
NEW4 = ["Malurus cyaneus_Superb Fairywren", "Cracticus torquatus_Grey Butcherbird",
        "Platycercus elegans_Crimson Rosella"]   # varied sounds, 20 December (Spotted Dove dropped: 7 recordings)
NEW5 = ["Vanellus miles_Masked Lapwing", "Zosterops lateralis_Silvereye",
        "Philemon corniculatus_Noisy Friarbird"]   # common Sydney birds, to test the 14-bird backbone (Rainbow Lorikeet is restricted on xeno-canto)
NEW6 = ["Rhipidura leucophrys_Willie Wagtail", "Anthochaera chrysoptera_Little Wattlebird",
        "Alisterus scapularis_Australian King Parrot"]   # common Sydney birds, 20 December

if __name__ == "__main__":
    sets = {"--new": [NEW], "--new4": [NEW, NEW4], "--new5": [NEW, NEW4, NEW5], "--new6": [NEW, NEW4, NEW5, NEW6]}
    if sys.argv[1] in sets:
        SP = SP + [b for s in sets[sys.argv[1]] for b in s]
        sys.argv.pop(1)
    m = birdnet.load("acoustic", "3.0", "tf", library="litert")
    missing = [s for s in SP if s not in set(m.species_list)]
    if missing:
        sys.exit(f"not in BirdNET's list: {missing}")
    out, files = sys.argv[1], sys.argv[2:]
    t, dfs, skipped = time.time(), [], []
    for i, f in enumerate(files):
        try:
            dfs.append(m.predict(f, top_k=len(SP), default_confidence_threshold=0.05, overlap_duration_s=1.5,
                                 custom_species_list=SP).to_dataframe())
        except Exception:
            skipped.append(f)
        if i % 25 == 0:
            print(f"{i}/{len(files)} files, {time.time() - t:.0f} s", flush=True)
    pd.concat(dfs).to_csv(out, index=False)
    open(out.rsplit(".", 1)[0] + ".skipped.txt", "w").write("".join(s + "\n" for s in skipped))
    open(out.rsplit(".", 1)[0] + ".files.txt", "w").write("".join(f + "\n" for f in files if f not in skipped))
    print(f"{len(files)} files, {len(skipped)} skipped, {time.time() - t:.1f} s", flush=True)
