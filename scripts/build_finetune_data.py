"""Training data of the three fine-tunes from the model's own samples (the recipe: reproduce/fine_tuning_data.sh of the
supplementary data).

stability RUN OUT
    Stability pairs: every sample of RUN (relaxed with MACE-MP-0b3 + D3(BJ) by scripts/relax.py --potential mace and
    checked by scripts/check.py) whose relaxation ends at a maximum force of at most 0.1 eV/A and whose relaxed
    structure passes the six checks (valid6). Pair: the generated coordinates xs and declared bonds dp as the source,
    the relaxed structure (x, L) and its bonds (pairs) as the target.
sources OUT RUN [RUN ...]
    Repair sources: every sample of the runs that fails the training check as generated (valid6 and the chemistry
    check; scripts/check.py --stages as_generated, scripts/chemistry.py --stage as_generated), as stage-2 records.
repairs SOURCES PROPOSALS OUT [--nproc N]
    Repair pairs: for each source, its proposals (the samples.pkl of the 16 refinement runs listed in PROPOSALS, one
    path per line) in order of their RMS displacement from the source; the first that passes the training check as
    generated becomes the target of the source. Each pair is written twice, so that it is drawn twice per epoch (keys
    100000 + source key).
realisability PROPOSALS OUT RUN [RUN ...]
    Stage-1 data: every stage-1 proposal with k / n, the share of the runs built from it (one structure each) that pass
    the training check as generated.
"""
import argparse
import multiprocessing as mp
import os
import pickle
import signal
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FMAX = 0.1
KEY0 = 100000
CHEM_TIMEOUT = 1200.0
CHECK_TIMEOUT = 300.0


def _save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(obj, open(str(path) + ".tmp", "wb"))
    os.replace(str(path) + ".tmp", path)


def _flags(path, col="valid6"):
    """key -> a boolean column of a checks table (a check that crashed or timed out fails)."""
    D = pd.read_csv(path)
    return dict(zip(D.key.astype(int), D[col].fillna(False).astype(bool)))


def _within(seconds, f, *args):
    """f(*args), or TimeoutError after the given wall-clock time."""
    def late(signum, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return f(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _relaxed(run):
    return {r["key"]: r for p in sorted((run / "relax").glob("relax_*.pkl")) for r in pickle.load(open(p, "rb"))}


def stability(run, out):
    from loopmof.bonds import pairs_of

    run = Path(run)
    S = {s["key"]: s for s in pickle.load(open(run / "samples.pkl", "rb")) if s.get("dec") is not None}
    R = _relaxed(run)
    ok = _flags(run / "checks_relaxed.csv")
    rows = []
    for k, r in sorted(R.items()):
        if "error" in r or r.get("fmax_final", 1e9) > FMAX or k not in S or not ok.get(k, False):
            continue
        s = S[k]
        Z = np.asarray(s["dec"]["Z"], np.int64)
        L1 = np.asarray(r["relaxed_lattice"], np.float64)
        x1 = np.mod(np.asarray(r["relaxed_frac"], np.float64), 1.0)
        rows.append({"key": k, "Z": Z, "x": x1, "L": L1.astype(np.float32),
                     "xs": np.mod(np.asarray(s["dec"]["frac"], np.float64), 1.0),
                     "dp": np.asarray(s["declared_pairs"], np.int32).reshape(-1, 2), "pairs": pairs_of(L1, x1, Z)})
    _save(rows, out)
    print(f"{run}: {len(S)} samples, {len(R)} relaxed -> {len(rows)} stability pairs", flush=True)


def training_check(run):
    """Per key of a run: the training check as generated (valid6 and the chemistry check)."""
    run = Path(run)
    mc = _flags(run / "checks_as_generated.csv")
    ch = {int(r["key"]): r for r in pickle.load(open(run / "chemistry_as_generated.pkl", "rb")) if r is not None}
    out = {}
    for s in pickle.load(open(run / "samples.pkl", "rb")):
        k = int(s["key"])
        c = k in ch and bool(ch[k].get("chem_ok")) and ch[k].get("status") == "lewis"
        out[k] = mc.get(k, False) and c
    return out


def sources(out, runs):
    recs = []
    for d in map(Path, runs):
        ok = training_check(d)
        for s in pickle.load(open(d / "samples.pkl", "rb")):
            if ok.get(int(s["key"]), False) or s.get("dec") is None:
                continue
            recs.append({"key": len(recs), "name": s["name"],
                         "dec": {k: np.asarray(v) for k, v in s["dec"].items()},
                         "declared_pairs": np.asarray(s["declared_pairs"]).reshape(-1, 2)})
    _save(recs, out)
    print(f"{len(recs)} sources (failures of the training check) -> {out}", flush=True)


def _passes(i, dec):
    """The training check of one structure as generated: the chemistry check, then valid6 (a timeout fails)."""
    from loopmof.checks import check_structure
    from loopmof.chemistry import check

    try:
        r = _within(CHEM_TIMEOUT, check, (i, "", dec["Z"], dec["frac"], dec["lattice"], {}))
    except TimeoutError:
        return False
    if not (r.get("chem_ok") and r.get("status") == "lewis"):
        return False
    try:
        return bool(_within(CHECK_TIMEOUT, check_structure, dec["lattice"], dec["Z"], dec["frac"])["valid6"])
    except Exception:  # noqa: BLE001
        return False


def _verify(item):
    """The proposals of one source in order of RMS displacement (minimum image, mean translation removed); the first
    that passes the training check is the target, in the frame of the source."""
    i, L, xs, props = item
    order = []
    for j, dp in props:
        xp = np.asarray(dp["frac"], float)
        d = xp - xs
        d -= np.round(d)
        t = np.angle(np.mean(np.exp(2j * np.pi * d), axis=0)) / (2 * np.pi)
        da = d - t
        da -= np.round(da)
        rms = float(np.sqrt(np.mean(np.sum((da @ L) ** 2, 1))))
        order.append((rms, j, np.mod(xp - t, 1.0), dp))
    order.sort(key=lambda o: o[0])
    for rms, j, xa, dp in order:
        if _passes(i, dp):
            return {"key": i, "target": xa}
    return {"key": i, "target": None}


def repairs(sources_file, proposals, out, nproc):
    src = pickle.load(open(sources_file, "rb"))
    P = {}
    for j, path in enumerate(p for p in Path(proposals).read_text().split() if p):
        for s in pickle.load(open(path, "rb")):
            if s.get("dec") is not None:
                P.setdefault(int(s["key"]), []).append((j, s["dec"]))
    items = [(r["key"], np.asarray(r["dec"]["lattice"], float), np.mod(np.asarray(r["dec"]["frac"], float), 1.0),
              P.get(r["key"], [])) for r in src]
    with mp.get_context("spawn").Pool(nproc) as pool:
        R = pool.map(_verify, items, chunksize=1)
    from loopmof.bonds import pairs_of

    by = {r["key"]: r for r in src}
    rows = []
    for res in R:
        if res["target"] is None:
            continue
        s = by[res["key"]]
        Z, L = np.asarray(s["dec"]["Z"], int), np.asarray(s["dec"]["lattice"], np.float32)
        xa = res["target"]
        row = {"key": KEY0 + int(res["key"]), "Z": Z, "x": xa, "L": L,
               "xs": np.mod(np.asarray(s["dec"]["frac"], float), 1.0),
               "dp": np.asarray(s["declared_pairs"], np.int32).reshape(-1, 2),
               "pairs": np.asarray(pairs_of(np.asarray(L, float), xa, Z), np.int32).reshape(-1, 2)}
        rows += [row, dict(row)]
    _save(rows, out)
    print(f"{len(src)} sources -> {len(rows) // 2} repair targets ({len(rows)} rows) -> {out}", flush=True)


def realisability(proposals, out, runs):
    S1 = pickle.load(open(proposals, "rb"))
    checks = [training_check(d) for d in runs]
    V = np.asarray([[c.get(int(x["key"]), False) for x in S1] for c in checks], bool)
    rows = [{"key": int(x["key"]), "tokens": list(x["tokens"]), "k": int(V[:, i].sum()), "n": len(runs)}
            for i, x in enumerate(S1) if x.get("dec") is not None]
    _save(rows, out)
    print(f"{len(rows)} proposals x {len(runs)} runs; pass per structure {V.mean():.3f} -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stability", "sources", "repairs", "realisability"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    a = ap.parse_args()
    x = a.args
    if a.mode == "stability":
        stability(x[0], x[1])
    elif a.mode == "sources":
        sources(x[0], x[1:])
    elif a.mode == "repairs":
        repairs(x[0], x[1], x[2], a.nproc)
    else:
        realisability(x[0], x[1], x[2:])


if __name__ == "__main__":
    main()
