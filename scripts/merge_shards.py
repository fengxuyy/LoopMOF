"""Join the shards of a stage-2 run into one run folder.

    python scripts/merge_shards.py OUT/gen [--shards M]

Reads OUT/gen_sh0, OUT/gen_sh1, ... as written by scripts/sample_stage2.py --shard I/M and writes OUT/gen/samples.pkl
(sorted by key), OUT/gen/metrics.csv and OUT/gen/args.json (of shard 0). With --shards, every one of the M shards must
be present.
"""
import argparse
import glob
import json
import pickle
import re
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--shards", type=int, default=0)
    a = ap.parse_args()
    run = Path(a.run)
    sh = sorted(glob.glob(f"{run}_sh*"), key=lambda p: int(re.search(r"_sh(\d+)$", p).group(1)))
    sh = [Path(p) for p in sh if (Path(p) / "samples.pkl").exists()]
    if a.shards:
        found = {int(re.search(r"_sh(\d+)$", str(p)).group(1)) for p in sh}
        missing = sorted(set(range(a.shards)) - found)
        assert not missing, f"missing shards {missing}"
    sm = sorted((s for p in sh for s in pickle.load(open(p / "samples.pkl", "rb"))), key=lambda s: s["key"])
    assert len({s["key"] for s in sm}) == len(sm), "a key occurs in two shards"
    run.mkdir(parents=True, exist_ok=True)
    pickle.dump(sm, open(run / "samples.pkl", "wb"))
    pd.concat([pd.read_csv(p / "metrics.csv") for p in sh]).sort_values("key").to_csv(run / "metrics.csv", index=False)
    if (sh[0] / "args.json").exists():
        args = json.load(open(sh[0] / "args.json"))
        args["shard"] = f"merged from {len(sh)} shards"
        json.dump(args, open(run / "args.json", "w"), indent=1)
    print(f"{run}: {len(sm)} samples from {len(sh)} shards")


if __name__ == "__main__":
    main()
