"""Per-sample outcomes of a run from its relaxation, checks and chemistry check.

    python scripts/evaluate.py RUN [--as_given]

Writes RUN/outcomes.csv with one row per sample, in the format of the released data/experiments/runs/*/outcomes.csv:
key, name, n_atoms, formula; valid_as_generated (the 15 checks as generated), relaxed_valid (after relaxation),
graph_kept, strict_valid (relaxed_valid and graph_kept), plausible (relaxed_valid and the chemistry check on the
relaxed structure), as 1 or 0; chemistry_check (`passes` or the first failing condition); the relaxation
(relaxed_structure_available, energies per atom before and after, final maximum force, steps, converged); and
sampling_seconds when the run has a metrics.csv. A missing result counts as a failure, so the rates are shares of all
samples. --as_given (the QMOF reference): plausible and chemistry_check are the chemistry check of the structures as
given (scripts/chemistry.py --stage as_generated), without the relaxation requirement.
"""
import argparse
import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["key", "name", "n_atoms", "formula", "valid_as_generated", "relaxed_valid", "graph_kept", "strict_valid",
           "plausible", "chemistry_check", "relaxed_structure_available", "orb_energy_as_generated_eV_per_atom",
           "orb_energy_relaxed_eV_per_atom", "orb_final_max_force_eV_per_A", "relaxation_steps",
           "relaxation_converged"]


def flag(path, col="valid"):
    if not Path(path).exists():
        return {}
    D = pd.read_csv(path)
    return dict(zip(D.key.astype(int), D[col].fillna(False).astype(bool)))


def verdict(r):
    """The chemistry check's verdict on one structure: `passes` or the first condition it fails."""
    if r is None:
        return "no record"
    st = str(r.get("status"))
    if r.get("chem_ok"):
        return "passes"
    if st.startswith("polymeric"):
        return "polymeric non-metal component"
    if st == "unstable group":
        return "only Lewis structures with an unstable group"
    if st in ("no closed-shell Lewis structure", "hydrogen-only fragment") or st.startswith("element outside"):
        return "a component without a closed-shell Lewis structure"
    if st == "charges do not balance":
        return "charges do not balance the metals"
    if st == "lewis":
        return "a linker with SA score above 4.5" if not r.get("sanitize_fail") else "sanitisation failure"
    return "other: " + st


def formula(Z):
    from ase.symbols import Symbols
    return Symbols(np.asarray(Z, int)).get_chemical_formula() if len(Z) else ""


def outcomes(run, as_given=False):
    run = Path(run)
    S = pickle.load(open(run / "samples.pkl", "rb"))
    R = {int(r["key"]): r for f in glob.glob(str(run / "relax" / "relax_*.pkl")) for r in pickle.load(open(f, "rb"))}
    u, v = flag(run / "checks_as_generated.csv"), flag(run / "checks_relaxed.csv")
    X = {}
    f = run / ("chemistry_as_generated.pkl" if as_given else "chemistry_relaxed.pkl")
    if f.exists():
        X = {int(r["key"]): r for r in pickle.load(open(f, "rb")) if r is not None}
    rows = []
    for s in S:
        k = int(s["key"])
        r = R.get(k, {})
        ok_rel = "relaxed_lattice" in r
        Z = np.asarray(s["dec"]["Z"]) if s.get("dec") is not None else np.zeros(0, int)
        N = len(Z)
        chem = bool(X.get(k, {}).get("chem_ok"))
        rows.append({
            "key": k, "name": s.get("name", ""), "n_atoms": N, "formula": formula(Z),
            "valid_as_generated": int(u.get(k, False)), "relaxed_valid": int(v.get(k, False)),
            "graph_kept": int(bool(r.get("graph_kept", False))),
            "_chem": chem,
            "chemistry_check": verdict(X.get(k)) if X else "no record",
            "relaxed_structure_available": int(ok_rel),
            "orb_energy_as_generated_eV_per_atom": r["e_init"] / N if ok_rel else np.nan,
            "orb_energy_relaxed_eV_per_atom": r["e_final"] / N if ok_rel else np.nan,
            "orb_final_max_force_eV_per_A": r.get("fmax_final", np.nan) if ok_rel else np.nan,
            "relaxation_steps": r.get("steps", np.nan) if ok_rel else np.nan,
            "relaxation_converged": int(bool(r.get("converged"))) if ok_rel else np.nan,
        })
    D = pd.DataFrame(rows)
    D["strict_valid"] = (D.relaxed_valid.astype(bool) & D.graph_kept.astype(bool)).astype(int)
    D["plausible"] = (D._chem if as_given else D.relaxed_valid.astype(bool) & D._chem).astype(int)
    cols = list(COLUMNS)
    if (run / "metrics.csv").exists():
        m = pd.read_csv(run / "metrics.csv")
        D["sampling_seconds"] = D.key.map(dict(zip(m.key.astype(int), m.seconds)))
        cols.append("sampling_seconds")
    return D[cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--as_given", action="store_true", help="plausible = chemistry check of the given structures")
    a = ap.parse_args()
    D = outcomes(a.run, a.as_given)
    D.to_csv(Path(a.run) / "outcomes.csv", index=False)
    D["strict_and_plausible"] = D.strict_valid & D.plausible
    cols = ["valid_as_generated", "relaxed_valid", "graph_kept", "strict_valid", "plausible", "strict_and_plausible"]
    print(f"{a.run}: {len(D)} samples; " + ", ".join(f"{c} {100 * np.mean(D[c]):.1f}%" for c in cols))


if __name__ == "__main__":
    main()
