"""Relax the structures of a run on one GPU and test whether each keeps its bond graph.

    python scripts/relax.py RUN                                   # Orb-v3 + D3(BJ), as in the evaluation
    python scripts/relax.py RUN --potential mace --mace_model mace-mp-0b3-medium.model   # stability pairs
    python scripts/relax.py RUN --shard 3/16                      # structures 3, 19, 35, ... (parallel shards)

Reads RUN/samples.pkl and writes RUN/relax/relax_<shard>.pkl, a list of records {"key", "N", "converged", "steps",
"e_init", "e_final", "e_per_atom", "fmax_final", "seconds", "graph_kept", "relaxed_lattice", "relaxed_frac", "Z"}
(or "error"), saved after every structure; a stopped shard resumes where it stopped. A relaxation that takes more than
--timeout seconds is recorded as failed.
"""
import argparse
import pickle
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.relax import get_calculator, graph_edges, relax_job  # noqa: E402


class _Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def jobs_of(run):
    """One job per generated structure, with its own bond graph as the reference of the graph-kept test."""
    jobs = []
    for s in pickle.load(open(run / "samples.pkl", "rb")):
        d = s["dec"]
        if d is None:
            continue
        ei, ej, en = graph_edges(d["lattice"], d["frac"], d["Z"])
        jobs.append({"key": s["key"], "lattice": d["lattice"], "Z": d["Z"], "frac": d["frac"], "ei": ei, "ej": ej,
                     "en": en})
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--potential", default="orb", choices=["orb", "mace"])
    ap.add_argument("--mace_model", default=None, help="MACE-MP-0b3 medium model file (--potential mace)")
    ap.add_argument("--orb_weights", default=None, help="local Orb-v3 conservative-inf-MPA checkpoint")
    ap.add_argument("--shard", default="0/1", help="I/M: structures I, I+M, ...")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per structure")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.potential == "mace" and not a.mace_model:
        ap.error("--potential mace needs --mace_model (the MACE-MP-0b3 medium model file)")
    run = Path(a.run)
    i, m = map(int, a.shard.split("/"))
    jobs = jobs_of(run)[i::m]
    out = run / "relax" / f"relax_{i:03d}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = pickle.load(open(out, "rb")) if out.exists() else []
    done = {r["key"] for r in recs}
    calc = get_calculator(a.potential, a.device, mace_model=a.mace_model, orb_weights=a.orb_weights)
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    for job in jobs:
        if job["key"] in done:
            continue
        signal.alarm(a.timeout)
        try:
            rec = relax_job(job, calc)
        except _Timeout:
            rec = {"key": job["key"], "N": len(job["Z"]), "error": f"timeout after {a.timeout} s"}
        finally:
            signal.alarm(0)
        rec["potential"] = a.potential
        recs.append(rec)
        pickle.dump(recs, open(out.with_suffix(".tmp"), "wb"))
        out.with_suffix(".tmp").replace(out)
        print(f"{len(recs)}/{len(jobs)} key {job['key']} {time.time() - t0:.0f} s; steps {rec.get('steps')} "
              f"converged {rec.get('converged')} graph kept {rec.get('graph_kept')}", flush=True)


if __name__ == "__main__":
    main()
