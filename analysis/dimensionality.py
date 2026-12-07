"""Dimensionality of structures, and the links that stage 2 omits (Tables S13 and S14).

    python analysis/dimensionality.py dims STRUCTURES OUT.csv [--nproc 16]
    python analysis/dimensionality.py links QMOF GENERATED OUT.csv [--dims QMOF_DIMS.csv,GENERATED_DIMS.csv] [--nproc 16]

dims: the dimensionality of every structure, the periodicity of its largest bonded component (0 molecule, 1 chain,
2 layer, 3 framework) under the bond rule of loopmof/bonds.py. STRUCTURES is a run's structures.tar.gz (its relaxed
structures are used) or a pickle of records {"key", "name", "dec": {"lattice", "Z", "frac"}} whose structures are used
as given (data/experiments/inputs/qmof-heldout-3000.pkl: the QMOF structures as deposited).

links: the QMOF frameworks (QMOF: the records of the deposited structures) paired by name with what stage 2 builds from
their compositions and cells (GENERATED: the structures.tar.gz of the run given-composition-and-cell, relaxed), for the
pairs in which the QMOF structure is three-dimensional and the rebuilt one is a layer or a framework. --dims takes the
dimensionality tables of both sides (default: computed here); rows with left_out = 1 are skipped. Per pair:
  group                         layer or framework (the dimensionality of the rebuilt structure)
  critical_<F>                  1 if removing every bond of family F leaves the QMOF structure below three dimensions;
                                families M-N, M-O(inorg) (oxygen bonded to no carbon), M-O(C), M-other
  qmof_<F>, generated_<F>       bonds of the family in each structure (also M-M and nonmetal)
  qmof_terminal, generated_terminal    organic ligands (carbon-containing non-metal components) bound to a single metal
  qmof_extra, generated_extra   periodic components besides the largest
"""
import argparse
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
FAMILIES = ("M-N", "M-O(C)", "M-O(inorg)", "M-other")


def graph(Z, frac, L):
    """Bonds (i <= j, one direction per periodic bond) and their families."""
    from loopmof.bonds import METALS, bond_graph

    Z = np.asarray(Z, int)
    g = bond_graph(np.asarray(L, float), np.mod(np.asarray(frac, float), 1.0), Z)
    I, J, O = g["i"].tolist(), g["j"].tolist(), [tuple(x) for x in g["n"].tolist()]
    keep = [k for k, (i, j, o) in enumerate(zip(I, J, O)) if i < j or (i == j and o > (0, 0, 0))]
    I, J, O = [I[k] for k in keep], [J[k] for k in keep], [O[k] for k in keep]
    ism = np.array([bool(METALS[z]) for z in Z])
    nbr = [set() for _ in Z]
    for i, j in zip(I, J):
        nbr[i].add(j)
        nbr[j].add(i)
    has_c = np.array([any(Z[v] == 6 for v in nbr[a]) for a in range(len(Z))])
    fam = []
    for i, j in zip(I, J):
        if ism[i] == ism[j]:
            fam.append("M-M" if ism[i] else "nonmetal")
            continue
        x = j if ism[i] else i
        fam.append("M-N" if Z[x] == 7 else ("M-O(C)" if has_c[x] else "M-O(inorg)") if Z[x] == 8 else "M-other")
    return {"Z": Z, "ism": ism, "I": I, "J": J, "O": O, "fam": fam}


def components(G, drop=()):
    """Connected components (in order of their first atom) with the rank of their lattice windings."""
    n = len(G["Z"])
    adj = [[] for _ in range(n)]
    for i, j, o, f in zip(G["I"], G["J"], G["O"], G["fam"]):
        if f in drop:
            continue
        adj[i].append((j, np.asarray(o)))
        adj[j].append((i, -np.asarray(o)))
    comp, off, out = -np.ones(n, int), np.zeros((n, 3), int), []
    for s in range(n):
        if comp[s] >= 0:
            continue
        c = len(out)
        comp[s], q, mem, wind = c, [s], [s], []
        while q:
            u = q.pop()
            for v, o in adj[u]:
                ov = off[u] + o
                if comp[v] < 0:
                    comp[v], off[v] = c, ov
                    q.append(v)
                    mem.append(v)
                elif np.any(ov - off[v] != 0):
                    wind.append(ov - off[v])
        out.append({"atoms": mem, "rank": int(np.linalg.matrix_rank(np.array(wind))) if wind else 0})
    return comp, out


def dimensionality(Z, frac, L):
    _, cs = components(graph(Z, frac, L))
    return max(cs, key=lambda c: len(c["atoms"]))["rank"]


def describe(G):
    _, cs = components(G)
    big = max(cs, key=lambda c: len(c["atoms"]))
    Z, ism = G["Z"], G["ism"]
    sub = {"Z": Z, "ism": ism, "I": [], "J": [], "O": [], "fam": []}
    for i, j, o, f in zip(G["I"], G["J"], G["O"], G["fam"]):
        if f == "nonmetal":
            sub["I"].append(i), sub["J"].append(j), sub["O"].append(o), sub["fam"].append(f)
    scomp, scs = components(sub)
    metals_of = [set() for _ in scs]
    for i, j, f in zip(G["I"], G["J"], G["fam"]):
        if f.startswith("M-") and f != "M-M":
            x, m = (j, i) if ism[i] else (i, j)
            metals_of[scomp[x]].add(m)
    term = sum(1 for k, c in enumerate(scs) if not any(ism[a] for a in c["atoms"])
               and any(Z[a] == 6 for a in c["atoms"]) and len(metals_of[k]) == 1)
    extra = sum(1 for c in cs if c is not big and c["rank"] >= 1)
    return big["rank"], Counter(G["fam"]), term, extra


def _dim_item(item):
    key, name, Z, frac, L = item
    return {"key": key, "name": name, "n_atoms": len(Z), "dimensionality": dimensionality(Z, frac, L)}


def _cif_atoms(text):
    from ase.io.cif import parse_cif

    a = next(iter(parse_cif(io.StringIO(text)))).get_unsymmetrized_structure()
    return a.get_atomic_numbers(), a.get_scaled_positions(wrap=False), np.array(a.get_cell())


def structures(src):
    """(key, name, Z, frac, lattice) of the relaxed structures of a structures.tar.gz or the records of a pickle."""
    src = Path(src)
    if src.suffix == ".pkl":
        return [(int(r["key"]), r.get("name", ""), r["dec"]["Z"], r["dec"]["frac"], r["dec"]["lattice"])
                for r in pickle.load(open(src, "rb")) if r.get("dec") is not None]
    names = {}
    oc = src.parent / "outcomes.csv"
    if oc.exists():
        names = dict(zip(*pd.read_csv(oc, usecols=["key", "name"]).values.T))
    out = []
    with tarfile.open(src) as tf:
        for m in tf.getmembers():
            kind, f = m.name.split("/")
            if kind == "relaxed":
                k = int(f[:-4])
                out.append((k, names.get(k, ""), *_cif_atoms(tf.extractfile(m).read().decode())))
    return sorted(out, key=lambda x: x[0])


def _link_item(item):
    name, group, real, gen = item
    R, Gg = graph(*real), graph(*gen)
    _, rf, rt, rx = describe(R)
    _, gf, gt, gx = describe(Gg)
    row = {"name": name, "group": group}
    for f in FAMILIES:
        row[f"critical_{f}"] = int(max(c["rank"] for c in components(R, drop=(f,))[1]) < 3)
    for f in FAMILIES + ("M-M", "nonmetal"):
        row[f"qmof_{f}"], row[f"generated_{f}"] = rf.get(f, 0), gf.get(f, 0)
    row.update(qmof_terminal=rt, generated_terminal=gt, qmof_extra=rx, generated_extra=gx)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dims", "links"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--dims", default="")
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    pool = get_context("spawn").Pool(a.nproc)
    if a.mode == "dims":
        rows = pool.map(_dim_item, structures(a.args[0]), chunksize=8)
        D = pd.DataFrame(rows)
        D.to_csv(a.args[1], index=False)
        print(f"{len(D)} structures: " + ", ".join(f"{d}D {100 * (D.dimensionality == d).mean():.1f}%" for d in range(4)))
        return
    real = {s[1]: s for s in structures(a.args[0])}
    gen = structures(a.args[1])
    if a.dims:
        dq, dg = (pd.read_csv(f) for f in a.dims.split(","))
    else:
        dq = pd.DataFrame(pool.map(_dim_item, list(real.values()), chunksize=8))
        dg = pd.DataFrame(pool.map(_dim_item, gen, chunksize=8))
    for d in (dq, dg):
        if "left_out" not in d:
            d["left_out"] = 0
    rdim = {n: x for n, x, lo in zip(dq.name, dq.dimensionality, dq.left_out) if not lo}
    gdim = {k: x for k, x, lo in zip(dg.key, dg.dimensionality, dg.left_out) if not lo}
    jobs = [(s[1], "layer" if gdim[s[0]] == 2 else "framework", real[s[1]][2:], s[2:]) for s in gen
            if rdim.get(s[1]) == 3 and gdim.get(s[0]) in (2, 3)]
    D = pd.DataFrame(pool.map(_link_item, jobs, chunksize=4))
    D.to_csv(a.args[2], index=False)
    print(f"{len(D)} pairs: {D.group.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
