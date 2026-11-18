"""Sample compositions and cells from stage 1 and write them as records for scripts/sample_stage2.py.

    python scripts/sample_stage1.py ../models/loopmof-finetuned/stage1.pt runs/proposals --n 3000 --seed 0

Writes OUT/samples.pkl, a list of {"key": i, "name": "u<seed>_<i>", "tokens", "dec": {"lattice", "Z", "frac"}} with
the Niggli-reduced cell ("frac" is a placeholder: stage 2 starts from noise).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.stage1 import decode, load_stage1, sample, to_structure_input  # noqa: E402


def proposals(model, n, seed, dev, bs=256):
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    seqs = []
    for i in range(0, n, bs):
        seqs += sample(model, min(bs, n - i), gen, dev)
    out = []
    for i, t in enumerate(seqs):
        rec = {"key": i, "name": f"u{seed:02d}_{i:05d}", "tokens": t, "dec": None}
        d = decode(t, rng)
        if d is not None:
            Z, _, L = to_structure_input(*d)
            rec["dec"] = {"lattice": L, "Z": Z, "frac": np.zeros((len(Z), 3))}
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="stage-1 model file")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    model, _ = load_stage1(args.ckpt, dev)
    recs = proposals(model, args.n, args.seed, dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump(recs, open(out / "samples.pkl", "wb"))
    print(f"{len(recs)} proposals ({sum(r['dec'] is None for r in recs)} malformed) -> {out / 'samples.pkl'}")


if __name__ == "__main__":
    main()
