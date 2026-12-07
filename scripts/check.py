"""MOFChecker checks of a run's structures as generated and after relaxation (CPU).

    python scripts/check.py RUN [--nproc 64]

Reads RUN/samples.pkl and RUN/relax/relax_*.pkl and writes RUN/checks_as_generated.csv and RUN/checks_relaxed.csv
(one row per structure: every check, valid, valid6 and the MOFChecker graph hashes). A structure whose checks take
more than 300 s or crash the worker fails.
"""
import argparse
import glob
import os
import pickle
import signal
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TIMEOUT = 300


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def work(item):
    from loopmof.checks import check_structure

    key, lattice, Z, frac = item
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIMEOUT)
    try:
        r = check_structure(lattice, Z, frac)
    except Timeout:
        r = {"error": "timeout", "valid": False, "valid6": False}
    except Exception as e:  # noqa: BLE001
        r = {"error": f"{type(e).__name__}: {e}"[:200], "valid": False, "valid6": False}
    finally:
        signal.alarm(0)
    r["key"] = key
    return r


def run_items(items, nproc):
    """Chunks of fresh process pools (a worker killed by a crash breaks only its chunk), two attempts, then one
    process per remaining structure; a structure that still crashes fails."""
    done, todo = {}, list(items)
    chunk = nproc * 20
    for _ in range(2):
        for c0 in range(0, len(todo), chunk):
            try:
                with ProcessPoolExecutor(nproc) as ex:
                    futs = {ex.submit(work, it): it for it in todo[c0 : c0 + chunk]}
                    for f, it in futs.items():
                        try:
                            done[it[0]] = f.result()
                        except BrokenProcessPool:
                            pass
            except BrokenProcessPool:
                pass
        todo = [it for it in todo if it[0] not in done]
    for it in todo:
        with ProcessPoolExecutor(1) as ex:
            try:
                done[it[0]] = ex.submit(work, it).result(timeout=TIMEOUT + 100)
            except Exception:  # noqa: BLE001
                done[it[0]] = {"key": it[0], "error": "crash", "valid": False, "valid6": False}
    return pd.DataFrame([done[it[0]] for it in items])


def items_of(run, stage):
    if stage == "relaxed":
        recs = [r for f in sorted(glob.glob(str(run / "relax" / "relax_*.pkl"))) for r in pickle.load(open(f, "rb"))]
        return [(r["key"], r["relaxed_lattice"], r["Z"], r["relaxed_frac"]) for r in recs if "relaxed_lattice" in r]
    return [(s["key"], s["dec"]["lattice"], s["dec"]["Z"], s["dec"]["frac"])
            for s in pickle.load(open(run / "samples.pkl", "rb")) if s.get("dec") is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    ap.add_argument("--stages", default="as_generated,relaxed")
    a = ap.parse_args()
    run = Path(a.run)
    for stage in a.stages.split(","):
        out = run / f"checks_{stage}.csv"
        if out.exists():
            continue
        items = items_of(run, stage)
        print(f"{run} {stage}: {len(items)} structures", flush=True)
        D = run_items(items, a.nproc)
        D.to_csv(str(out) + ".tmp", index=False)
        os.replace(str(out) + ".tmp", out)
        print(f"  valid {D.valid.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
