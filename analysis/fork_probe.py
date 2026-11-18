"""Where a descent decides its outcome: the fork probe of Figure S1.

    python analysis/fork_probe.py run FORK OUT [--shard I/M] [--model MODEL] [--proposals PROPOSALS]
    python analysis/fork_probe.py merge OUT
    python scripts/check.py OUT/<FORK>b<B> --stages as_generated          (for every fork point and branch)
    python analysis/fork_probe.py report DIR [--csv figure_s1.csv]

run: the final stage-2 model builds structures from the first 300 proposals (keys 0-299) of PROPOSALS (default
data/experiments/inputs/proposals-finetuned-restarts.pkl) with a plain descent of 200 steps at four loops, without
restarts (window 1.0,0.3,0,115,45,85, no band), four times per proposal. FORK sL splits every descent at the first
step whose batch-median noise level is at or below L A: the four branches share the trajectory down to that step and
draw fresh noise from it on (trunk seed 170500 for every fork point; branch b reseeds with
170500 + 1000 round(100 L) + 100 + b, plus the batch offset). FORK f0 draws four independent samples (seeds 171000 + b).
The four branches of a fork point run in one process, since the sampler is bit-exact only within a process. The
paper's fork points are f0, s3.0, s2.0, s1.73, s1.41, s1.15, s1.0, s0.7, s0.5, s0.3 and s0.15, each in eight shards
(--shard 0/8 ... 7/8), which writes OUT/<FORK>b<B>/samples_sh<I>.pkl and metrics_sh<I>.csv; merge joins the shards
into samples.pkl and metrics.csv (which holds each structure's noise level at the fork, fork_sigma).

report: per fork point, the median noise level at the fork, validity as generated (all 15 MOFChecker checks), the
intraclass correlation of validity among the four branches (one-way ANOVA; the correlation between the outcomes of two
continuations of one state) and the share of bonds that two branches have in common (|B1 & B2| / |B1 | B2| of the bond
graphs of their structures, mean over the six pairs of branches). Each agreement is also scaled so that 0 is its
value for independent samples (f0) and 1 its value for the split at 0.15 A, as plotted in Figure S1. DIR is either
the released data/experiments/analyses/fork-probe (outcomes.csv and structures.tar.gz) or an OUT folder of run,
merge and check.
"""
import argparse
import glob
import io
import pickle
import sys
import tarfile
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
RELEASE = CODE.parent
MODEL = RELEASE / "models" / "loopmof-finetuned" / "stage2.pt"
PROPOSALS = RELEASE / "data" / "experiments" / "inputs" / "proposals-finetuned-restarts.pkl"
FORKS = ("f0", "s3.0", "s2.0", "s1.73", "s1.41", "s1.15", "s1.0", "s0.7", "s0.5", "s0.3", "s0.15")
WINDOW = (1.0, 0.3, 0, 115, 45, 85)
SEED, SEED0, NKEYS, K = 170500, 171000, 300, 4


def run_fork(fork, out, shard="", model_path=MODEL, proposals=PROPOSALS):
    import torch
    from loopmof.stage2 import load_stage2
    from sample_stage2 import run

    recs = [{"key": s["key"], "name": s["name"], **s["dec"]} for s in pickle.load(open(proposals, "rb"))
            if s["dec"] is not None and s["key"] < NKEYS]
    tag = ""
    if shard:
        i, m = map(int, shard.split("/"))
        recs, tag = recs[i::m], f"_sh{i}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_stage2(model_path, dev)
    for b in range(K):
        if fork == "f0":
            seed, fk = SEED0 + b, None
        else:
            lv = float(fork[1:])
            seed, fk = SEED, (lv, SEED + 1000 * int(round(100 * lv)) + 100 + b)
        sm, met = run(model, recs, dev, "gen", 0.0, 4, 16, seed, WINDOW, None, 1000000, None, fk)
        o = Path(out) / f"{fork}b{b}"
        o.mkdir(parents=True, exist_ok=True)
        pickle.dump(sm, open(o / f"samples{tag}.pkl", "wb"))
        met.to_csv(o / f"metrics{tag}.csv", index=False)
        print(f"{fork} branch {b}: {len(sm)} structures", flush=True)


def merge(out):
    for d in sorted(Path(out).glob("*b[0-9]")):
        sh = sorted(glob.glob(str(d / "samples_sh*.pkl")))
        if not sh:
            continue
        sm = sorted((s for f in sh for s in pickle.load(open(f, "rb"))), key=lambda s: s["key"])
        pickle.dump(sm, open(d / "samples.pkl", "wb"))
        met = pd.concat([pd.read_csv(f.replace("samples_sh", "metrics_sh").replace(".pkl", ".csv")) for f in sh])
        met.sort_values("key").to_csv(d / "metrics.csv", index=False)
        print(f"{d.name}: {len(sm)} structures from {len(sh)} shards", flush=True)


def icc(groups):
    """One-way ANOVA intraclass correlation of 0/1 outcomes in groups of equal size."""
    g = np.array(groups, float)
    n, k = g.shape
    gm = g.mean()
    msb = k * ((g.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((g - g.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def _pairs(item):
    from loopmof.bonds import pairs_of

    key, Z, L, x = item
    return key, {tuple(p) for p in pairs_of(np.asarray(L, float), np.asarray(x, float), np.asarray(Z)).tolist()}


def _cif_atoms(text):
    from ase.io.cif import parse_cif

    a = next(iter(parse_cif(io.StringIO(text)))).get_unsymmetrized_structure()
    return a.get_atomic_numbers(), np.array(a.get_cell()), a.get_scaled_positions(wrap=False)


def load(d):
    """-> outcomes (fork, branch, key, fork_level_A, valid_as_generated), structures {(fork, branch, key): (Z, L, x)}."""
    d = Path(d)
    if (d / "outcomes.csv").exists():
        T = pd.read_csv(d / "outcomes.csv")
        S = {}
        with tarfile.open(d / "structures.tar.gz") as tf:
            for m in tf.getmembers():
                f, b, name = m.name.split("/")
                S[(f, int(b[1:]), int(name[:-4]))] = _cif_atoms(tf.extractfile(m).read().decode())
        return T, S
    rows, S = [], {}
    for f in FORKS:
        for b in range(K):
            o = d / f"{f}b{b}"
            met = pd.read_csv(o / "metrics.csv")
            lv = dict(zip(met.key, met.fork_sigma)) if "fork_sigma" in met else {}
            c = pd.read_csv(o / "checks_as_generated.csv")
            ok = dict(zip(c.key, c.valid.fillna(False).astype(bool)))
            for s in pickle.load(open(o / "samples.pkl", "rb")):
                k = int(s["key"])
                rows.append({"fork": f, "branch": b, "key": k, "fork_level_A": lv.get(k, np.nan),
                             "valid_as_generated": int(ok.get(k, False))})
                S[(f, b, k)] = (s["dec"]["Z"], s["dec"]["lattice"], s["dec"]["frac"])
    return pd.DataFrame(rows), S


def report(d, csv="", nproc=16):
    T, S = load(d)
    with get_context("spawn").Pool(nproc) as pool:
        bonds = dict(pool.imap(_pairs, [(k, *v) for k, v in S.items()], chunksize=16))
    rows = []
    for f in FORKS:
        t = T[T.fork == f]
        keys = sorted(t.key.unique())
        v = t.pivot(index="key", columns="branch", values="valid_as_generated").loc[keys]
        shared = []
        for k in keys:
            sets = [bonds[(f, b, k)] for b in range(K)]
            shared.append(np.mean([len(a & c) / len(a | c) if (a | c) else 1.0 for a, c in combinations(sets, 2)]))
        lv = t.groupby("key").fork_level_A.first()
        rows.append({"fork": f, "level_median_A": float(lv.median()) if lv.notna().any() else np.nan,
                     "valid_as_generated": 100 * float(v.values.mean()), "icc_validity": float(icc(v.values)),
                     "bonds_shared": float(np.mean(shared))})
    R = pd.DataFrame(rows).set_index("fork")
    for c, n in (("icc_validity", "validity_fixed"), ("bonds_shared", "bonds_fixed")):
        R[n] = (R[c] - R.loc["f0", c]) / (R.loc["s0.15", c] - R.loc["f0", c])
    pd.set_option("display.width", 160)
    print(R.round(4), flush=True)
    if csv:
        R.to_csv(csv)
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "merge", "report"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--shard", default="")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--proposals", default=str(PROPOSALS))
    ap.add_argument("--csv", default="")
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "run":
        run_fork(a.args[0], a.args[1], a.shard, a.model, a.proposals)
    elif a.mode == "merge":
        merge(a.args[0])
    else:
        report(a.args[0], a.csv, a.nproc)


if __name__ == "__main__":
    main()
