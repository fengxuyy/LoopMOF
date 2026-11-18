"""Bond changes in relaxation and valence violations of generated structures (Table S5).

    python analysis/bond_changes.py STRUCTURES OUT.csv [--nproc 16]

STRUCTURES is a run's structures.tar.gz (as_generated/KEY.cif and relaxed/KEY.cif) or a run folder of the pipeline
(samples.pkl and relax/relax_*.pkl). For each structure, the bond graph of the generated structure (MOFChecker's
cutoffs, periodic images kept) is compared with that of its relaxed structure, whose coordinates are followed
continuously from the generated ones. Lost and gained bonds are classed as X-H, metal-ligand (M-O, M-N, M-other) or
organic (C-C, C-N/O, other), and the change as none, "metal-ligand only", "X-H only", "organic only" or "several"
(changes in more than one of the three groups). Valence violations are counted in the generated structure's graph:
H with a bond count other than one, C with fewer than two or more than four bonds, N with none or more than four, and O
with none or more than two non-metal partners.
"""
import argparse
import glob
import io
import pickle
import sys
import tarfile
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METAL_CLASSES = ("M-O", "M-N", "M-other")
ORGANIC_CLASSES = ("C-C", "C-N/O", "other organic")


def pair_class(za, zb, metals):
    if za == 1 or zb == 1:
        return "X-H"
    if metals[za] or metals[zb]:
        o = zb if metals[za] else za
        return "M-O" if o == 8 else "M-N" if o == 7 else "M-other"
    s = {za, zb}
    if s == {6}:
        return "C-C"
    if 6 in s and s & {7, 8}:
        return "C-N/O"
    return "other organic"


def valence_violations(Z, edges, metals):
    deg = np.zeros(len(Z), int)
    nonmetal = np.zeros(len(Z), int)
    for a, b, _ in edges:
        deg[a] += 1
        deg[b] += 1
        nonmetal[a] += not metals[Z[b]]
        nonmetal[b] += not metals[Z[a]]
    H, C, N, O = Z == 1, Z == 6, Z == 7, Z == 8
    v = (H & (deg != 1)) | (C & ((deg < 2) | (deg > 4))) | (N & ((deg == 0) | (deg > 4))) | \
        (O & ((nonmetal > 2) | (deg == 0)))
    return int(v.sum()), int((H | C | N | O).sum())


def one(item):
    from loopmof.bonds import METALS
    from loopmof.relax import bond_graph, edge_set

    key, Z, L0, x0, L1, x1 = item
    Z, L0, x0 = np.asarray(Z), np.asarray(L0, float), np.asarray(x0, float)
    g0 = bond_graph(L0, x0, Z)
    T0 = edge_set(g0["i"], g0["j"], g0["n"])
    v, n = valence_violations(Z, T0, METALS)
    row = {"key": key, "relaxed": int(L1 is not None), "valence_violations": v, "valence_checked_atoms": n}
    if L1 is None:
        return row
    L1 = np.asarray(L1, float)
    dx = np.asarray(x1, float) - x0
    x1u = x0 + dx - np.rint(dx)
    w = np.floor(x1u).astype(np.int64)
    g1 = bond_graph(L1, x1u - w, Z)
    T1 = {(a, b, tuple(int(c) for c in np.asarray(m) - w[b] + w[a])) for a, b, m in edge_set(g1["i"], g1["j"], g1["n"])}
    ch = Counter(pair_class(Z[a], Z[b], METALS) for a, b, _ in (T0 - T1) | (T1 - T0))
    groups = [g for g, cls in (("metal-ligand", METAL_CLASSES), ("X-H", ("X-H",)), ("organic", ORGANIC_CLASSES))
              if any(ch[c] for c in cls)]
    row.update({"n_lost": len(T0 - T1), "n_gained": len(T1 - T0),
                "change_class": "none" if not groups else f"{groups[0]} only" if len(groups) == 1 else "several"})
    return row


def _atoms(cif):
    """Every listed site of a CIF (generated structures can hold near-coincident atoms, which ase.io.read merges)."""
    from ase.io.cif import parse_cif
    a = next(iter(parse_cif(io.StringIO(cif)))).get_unsymmetrized_structure()
    return a.get_atomic_numbers(), np.array(a.get_cell()), a.get_scaled_positions(wrap=False)


def items(src):
    src = Path(src)
    if src.is_dir():
        S = pickle.load(open(src / "samples.pkl", "rb"))
        R = {int(r["key"]): r for f in glob.glob(str(src / "relax" / "relax_*.pkl")) for r in pickle.load(open(f, "rb"))}
        for s in S:
            if s.get("dec") is None:
                continue
            k, d = int(s["key"]), s["dec"]
            r = R.get(k, {})
            ok = "relaxed_lattice" in r
            yield (k, d["Z"], d["lattice"], d["frac"], r["relaxed_lattice"] if ok else None,
                   r["relaxed_frac"] if ok else None)
        return
    gen, rel = {}, {}
    with tarfile.open(src) as tf:
        for m in tf.getmembers():
            kind, name = m.name.split("/")
            (gen if kind == "as_generated" else rel)[int(name[:-4])] = tf.extractfile(m).read().decode()
    for k in sorted(gen):
        Z, L0, x0 = _atoms(gen[k])
        if k in rel:
            Z1, L1, x1 = _atoms(rel[k])
            assert np.array_equal(Z, Z1), k
        else:
            L1 = x1 = None
        yield k, Z, L0, x0, L1, x1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structures")
    ap.add_argument("out")
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    with get_context("spawn").Pool(a.nproc) as pool:
        rows = list(pool.imap(one, items(a.structures), chunksize=8))
    D = pd.DataFrame(rows).sort_values("key")
    D.to_csv(a.out, index=False)
    r = D[D.relaxed == 1]
    print(f"{len(D)} structures, {len(r)} relaxed: " + ", ".join(f"{c} {100 * (r.change_class == c).mean():.1f}%"
                                                             for c in ("none", "metal-ligand only", "several")) +
          f"; no valence violation {100 * (D.valence_violations == 0).mean():.1f}%")


if __name__ == "__main__":
    main()
