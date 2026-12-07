"""The chemistry check of plausibility (loopmof.chemistry) on a run's relaxed or as-generated structures (CPU).

    python scripts/chemistry.py RUN [--stage relaxed|as_generated] [--nproc 64]

Writes RUN/chemistry_<stage>.pkl, one record per structure (chem_ok, status, components with SMILES, charges and SA
scores, and diagnostics of failures). A structure whose check takes more than 1,200 s fails.
"""
import argparse
import glob
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing.connection import wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.chemistry import check  # noqa: E402

TIMEOUT = 1200.0


def items_of(run, stage):
    S = {s["key"]: s for s in pickle.load(open(run / "samples.pkl", "rb")) if s.get("dec") is not None}
    if stage == "as_generated":
        return [(k, s["name"], s["dec"]["Z"], s["dec"]["frac"], s["dec"]["lattice"], {})
                for k, s in S.items()]
    recs = [r for f in sorted(glob.glob(str(run / "relax" / "relax_*.pkl"))) for r in pickle.load(open(f, "rb"))]
    return [(r["key"], S[r["key"]]["name"], r["Z"], r["relaxed_frac"],
             r["relaxed_lattice"], {}) for r in recs if "relaxed_lattice" in r and r["key"] in S]


def _worker(conn):
    while True:
        msg = conn.recv()
        if msg is None:
            break
        i, item = msg
        conn.send((i, check(item)))


def run_pool(items, nproc, timeout=TIMEOUT):
    """Forked worker processes, one structure at a time; a structure over `timeout` s fails and its worker is
    replaced (each integer program has its own 120 s limit)."""
    ctx = mp.get_context("fork")
    out = [None] * len(items)
    todo = list(range(len(items)))[::-1]

    def start():
        a, b = ctx.Pipe()
        pr = ctx.Process(target=_worker, args=(b,), daemon=True)
        pr.start()
        return {"p": pr, "c": a, "i": None, "t": 0.0}

    def give(w):
        if todo:
            i = todo.pop()
            w["i"], w["t"] = i, time.time()
            w["c"].send((i, items[i]))
        else:
            w["i"] = None

    workers = [start() for _ in range(min(nproc, len(items)))]
    for w in workers:
        give(w)
    while any(w["i"] is not None for w in workers):
        ready = wait([w["c"] for w in workers if w["i"] is not None], timeout=1.0)
        for w in workers:
            if w["i"] is not None and w["c"] in ready:
                i, res = w["c"].recv()
                out[i] = res
                give(w)
        now = time.time()
        for k, w in enumerate(workers):
            if w["i"] is not None and now - w["t"] > timeout:
                i = w["i"]
                w["p"].kill()
                w["p"].join()
                it = items[i]
                out[i] = {"key": it[0], "name": it[1], "N": len(it[2]), **it[5], "status": "timeout (task)",
                          "lewis": False, "chem_ok": False}
                workers[k] = start()
                give(workers[k])
    for w in workers:
        try:
            w["c"].send(None)
        except (BrokenPipeError, OSError):
            pass
        w["p"].join(timeout=5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--stage", default="relaxed", choices=["relaxed", "as_generated"])
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    a = ap.parse_args()
    run = Path(a.run)
    items = items_of(run, a.stage)
    print(f"{run} {a.stage}: {len(items)} structures", flush=True)
    res = run_pool(items, a.nproc)
    out = run / f"chemistry_{a.stage}.pkl"
    pickle.dump(res, open(str(out) + ".tmp", "wb"))
    os.replace(str(out) + ".tmp", out)
    st = Counter(str(r["status"]) for r in res)
    print("status: " + ", ".join(f"{k} {v}" for k, v in st.most_common(8)), flush=True)
    print(f"chem_ok {sum(r['chem_ok'] for r in res) / max(len(res), 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
