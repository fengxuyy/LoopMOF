"""Build structures with stage 2 for given compositions and cells.

Generation from stage-1 proposals with the paper's sampler (four loops, four band restarts and twelve window
restarts, 920 network calls per structure):
    python scripts/sample_stage2.py ../models/loopmof-finetuned/stage2.pt runs/samples --ref proposals.pkl --generate
Oracle runs on reference structures (Figure 6a): --refine 0.52,1.73 re-noises the reference to sigma = r / sqrt(3) and
samples from there with its bonds as the starting bond bits (the restart cycles of --band and --window still apply);
--fix metals|shell|heavy holds the metals, the metals and their bonded neighbours, or all non-hydrogen atoms at their
reference positions while the rest is generated.

The records (--ref) are a pickled list of dicts {"key", "name", "dec": {"lattice", "Z", "frac"}}, as written by
scripts/sample_stage1.py (where "frac" is unused) or for reference structures. Each mode writes samples.pkl (the same
records with the generated "frac" and the declared bond graph "declared_pairs") and metrics.csv (time per structure)
to OUT/gen<tag> or OUT/refine_<r><tag>. --shard I/M builds records I, I+M, ... and appends _shI to the tag.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.bonds import METALS, pairs_of  # noqa: E402
from loopmof.stage2 import add_noise, load_stage2, sample  # noqa: E402


def batch_spans(lens, bs, budget=0):
    """Consecutive batches of at most bs structures and, with a budget, at most `budget` atom pairs."""
    if not budget:
        return [(s, s + bs) for s in range(0, len(lens), bs)]
    out, i = [], 0
    while i < len(lens):
        j = i + 1
        while j < len(lens) and j - i < bs and (j - i + 1) * int(lens[j]) ** 2 <= budget:
            j += 1
        out.append((i, j))
        i = j
    return out


def shell_mask(d):
    """The metals and every atom bonded to a metal in the reference structure."""
    Z = np.asarray(d["Z"])
    met = METALS[Z]
    held = met.copy()
    pp = pairs_of(np.asarray(d["lattice"], float), np.asarray(d["frac"], float), Z)
    if len(pp):
        held[pp[met[pp[:, 0]], 1]] = True
        held[pp[met[pp[:, 1]], 0]] = True
    return held


def run(model, recs, dev, mode, r, loops, bs, seed, window, band=None, pair_budget=0, fix=None, fork=None):
    """Build all records in batches of similar size. mode "gen" generates the positions (holding the atoms selected
    by fix at their given positions), mode "refine" refines the given structures noised to sigma = r / sqrt(3).
    fork = (level, seed) reseeds every batch at the given noise level (the fork probe). Returns the samples and a
    table of metrics."""
    rng = np.random.default_rng([seed, int(r * 1000)])
    gen = torch.Generator(device=dev).manual_seed(seed)
    order = sorted(range(len(recs)), key=lambda k: len(recs[k]["Z"]))
    sm, rows = [], []
    for s, e in batch_spans([len(recs[k]["Z"]) for k in order], bs, pair_budget):
        ks = order[s:e]
        B, N = len(ks), max(len(recs[k]["Z"]) for k in ks)
        Z = np.zeros((B, N), np.int64)
        L = np.zeros((B, 3, 3), np.float32)
        pad = np.ones((B, N), bool)
        X = np.zeros((B, N, 3), np.float32)
        for b, k in enumerate(ks):
            d = recs[k]
            n = len(d["Z"])
            Z[b, :n], pad[b, :n], L[b] = d["Z"], False, d["lattice"]
            X[b, :n] = np.mod(d["frac"] + rng.random(3), 1.0)
        Zt, Lt, pt = (torch.from_numpy(a).to(dev) for a in (Z, L, pad))
        if mode == "refine":
            E = np.zeros((B, N, N), np.float32)
            for b, k in enumerate(ks):
                d = recs[k]
                pp = pairs_of(np.asarray(d["lattice"], float), np.asarray(d["frac"], float), np.asarray(d["Z"]))
                E[b, pp[:, 0], pp[:, 1]] = E[b, pp[:, 1], pp[:, 0]] = 1
        info = None
        if fork is not None:
            info = {}
            gen.manual_seed(seed + s)
        t0 = time.time()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if mode == "refine":
                sig = torch.full((B,), r / np.sqrt(3), device=dev)
                x_init = add_noise(torch.from_numpy(X).to(dev), Lt, pt, sig, gen)
                x, Ed = sample(model, Zt, Lt, pt, window, band, loops, x_init=x_init, sigma_start=sig,
                               e_init=torch.from_numpy(E).to(dev), gen=gen)
            else:
                fixed = None
                if fix == "metals":
                    fixed = (torch.as_tensor(METALS, device=dev)[Zt] & ~pt, torch.from_numpy(X).to(dev))
                elif fix == "shell":
                    FM = np.zeros((B, N), bool)
                    for b, k in enumerate(ks):
                        FM[b, : len(recs[k]["Z"])] = shell_mask(recs[k])
                    fixed = (torch.from_numpy(FM).to(dev) & ~pt, torch.from_numpy(X).to(dev))
                elif fix == "heavy":
                    fixed = ((Zt != 1) & ~pt, torch.from_numpy(X).to(dev))
                x, Ed = sample(model, Zt, Lt, pt, window, band, loops, fixed=fixed, gen=gen,
                               fork=None if fork is None else (fork[0], fork[1] + s, info))
        dt = (time.time() - t0) / B
        x = x.cpu().numpy().astype(np.float64)
        Ed = Ed.cpu().numpy()
        for b, k in enumerate(ks):
            d = recs[k]
            n = len(d["Z"])
            row = {"key": d["key"], "name": d["name"], "N": n, "seconds": dt}
            if info:
                xf = info["x"][b, :n].cpu().numpy().astype(np.float64)
                row["fork_sum"] = float((xf * np.arange(1, 3 * n + 1).reshape(n, 3)).sum())
                row["fork_sigma"] = float(info["sigma"][b])
            smp = {"key": d["key"], "name": d["name"],
                   "dec": {"lattice": L[b].astype(np.float64), "Z": Z[b, :n].copy(), "frac": x[b, :n]}}
            if mode == "gen" and fix == "shell":
                smp["fix_mask"] = FM[b, :n].copy()
            dp = {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(Ed[b, :n, :n], 1)))}
            smp["declared_pairs"] = np.array(sorted(dp), np.int32).reshape(-1, 2)
            rows.append(row)
            sm.append(smp)
        print(f"{mode} {r}: {len(sm)} / {len(recs)} ({dt:.2f} s per structure)", flush=True)
    sm.sort(key=lambda s: s["key"])
    return sm, pd.DataFrame(rows).sort_values("key")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="stage-2 model file")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--ref", required=True, help="records to build (pickle)")
    ap.add_argument("--generate", action="store_true", help="generate the positions")
    ap.add_argument("--refine", default="", help="comma-separated r (A): start from the given structures noised to "
                    "sigma = r / sqrt(3) (the restart cycles still apply)")
    ap.add_argument("--fix", choices=["metals", "shell", "heavy"], help="generation holding these atoms at their "
                    "given positions")
    ap.add_argument("--loops", type=int, default=None, help="loops per network call (default: the model's)")
    ap.add_argument("--window", default="1.0,0.3,12,115,45,85", help="HI,LO,K,N1,NW,NF: descent from the start to LO "
                    "in N1 steps, K window restarts (HI to LO in NW steps), NF steps to the end")
    ap.add_argument("--band", default="1.3,0.7,4,45", help="HB,LB,KB,NB: KB band restarts (HB to LB in NB steps) when "
                    "the first descent passes LB; empty = none")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pair_budget", type=int, default=1000000, help="at most this many atom pairs per batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="", help="I/M: only records I, I+M, ...")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    model, ck = load_stage2(args.ckpt, dev)
    recs = [{"key": s["key"], "name": s["name"], **s["dec"]} for s in pickle.load(open(args.ref, "rb"))
            if s["dec"] is not None]
    if args.shard:
        i, m = map(int, args.shard.split("/"))
        recs = recs[i::m]
        args.tag += f"_sh{i}"
    window = tuple(float(v) for v in args.window.split(","))
    band = tuple(float(v) for v in args.band.split(",")) if args.band else None
    todo = [("refine", float(r)) for r in args.refine.split(",") if r] + ([("gen", 0.0)] if args.generate else [])
    for mode, r in todo:
        o = Path(args.out) / ((f"refine_{r}" if mode == "refine" else "gen") + args.tag)
        o.mkdir(parents=True, exist_ok=True)
        loops = model.c.loops if args.loops is None else args.loops
        json.dump({**vars(args), "loops": loops, "epoch": ck["epoch"]}, open(o / "args.json", "w"), indent=1)
        sm, met = run(model, recs, dev, mode, r, args.loops, args.batch, args.seed, window, band, args.pair_budget,
                      args.fix if mode == "gen" else None)
        pickle.dump(sm, open(o / "samples.pkl", "wb"))
        met.to_csv(o / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
