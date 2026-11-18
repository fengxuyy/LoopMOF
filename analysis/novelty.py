"""Novelty of the LoopMOF database and its overlap with QMOF (Table 1 and Table S16).

    python analysis/novelty.py report [--nproc 16]
    python analysis/novelty.py copies OUT.csv [--same-formula] [--nproc 64]

report: the relaxed-valid structures of the database (data/loopmof-database/properties.csv) that are new to the 16,297
QMOF training structures (data/experiments/analyses/qmof/structures.csv) at each level, and the copies of QMOF
structures among them.
  bond graph       no training structure has the same MOFChecker graph hash (graph_hash)
  scaffold         the same for the undecorated scaffold hash (scaffold_hash)
  metal-node type  a node (its class and metal elements, column nodes) that no training structure has
  linker           a linker whose first InChIKey block (connectivity and hydrogens, from the linker SMILES with RDKit)
                   no training structure has
  topology         a periodic single-node net (CrystalNets.jl 1.2.0, canonical form; analyses/novelty/database_nets.csv
                   and the net_key column of the QMOF table) that no training structure has
Copies: structures with the bond graph of a training structure, or failing that of a held-out structure, and those of
them that StructureMatcher matches with such a structure (analyses/novelty/copies.csv). The wider search over every
held-out structure of the same reduced formula is analyses/novelty/heldout_same_formula.csv.

copies: recomputes copies.csv from the relaxed structures (data/loopmof-database/structures_cif.tar.gz) and the QMOF
structures (data/qmof-split/qmof_structures.pkl) with pymatgen's StructureMatcher at its default tolerances, at most
120 s per pair; with --same-formula, every relaxed-valid structure against every held-out structure of the same reduced
formula (heldout_same_formula.csv).
"""
import argparse
import io
import pickle
import re
import signal
import sys
import tarfile
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
DATA = CODE.parent / "data"
PROPS = DATA / "loopmof-database" / "properties.csv"
QMOF = DATA / "experiments" / "analyses" / "qmof" / "structures.csv"
NOV = DATA / "experiments" / "analyses" / "novelty"
ELEM = re.compile(r"[A-Z][a-z]?")
LIMIT = 120


def linker_key(smi):
    """First block of the standard InChIKey of a linker SMILES (the SMILES itself when RDKit cannot read it)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        m = Chem.MolFromSmiles(smi, sanitize=False)
        if m is not None:
            try:
                m.UpdatePropertyCache(strict=False)
                F = Chem.SanitizeFlags
                Chem.SanitizeMol(m, F.SANITIZE_FINDRADICALS | F.SANITIZE_SETAROMATICITY | F.SANITIZE_SETCONJUGATION
                                 | F.SANITIZE_SETHYBRIDIZATION, catchErrors=True)
            except Exception:
                m = None
    try:
        k = inchi.MolToInchiKey(m) if m is not None else ""
    except Exception:
        k = ""
    return smi, (k.split("-")[0] if k else "SMI:" + smi)


def node_types(s):
    out = set()
    for x in str(s).split(";"):
        if x.strip():
            cls, el = x.strip().rsplit(" ", 1)
            out.add((cls, frozenset(ELEM.findall(el))))
    return out


def smiles_set(s, sep):
    return {x.strip() for x in str(s).split(sep) if x.strip()}


def report(nproc=16):
    P = pd.read_csv(PROPS, keep_default_na=False, dtype=str, low_memory=False,
                    usecols=["sample_id", "formula", "n_atoms", "relaxed_valid", "graph_hash", "scaffold_hash",
                             "dimensionality", "nodes", "linkers_smiles"]).set_index("sample_id")
    V = P[P.relaxed_valid == "1"]
    Q = pd.read_csv(QMOF, keep_default_na=False, dtype=str)
    T, H = Q[Q.split == "train"], Q[Q.split != "train"]
    n = len(V)
    rows = {}
    tg, ts = set(T.graph_hash) - {""}, set(T.scaffold_hash) - {""}
    rows["bond graph"] = sum(bool(x) and x not in tg for x in V.graph_hash)
    rows["scaffold"] = sum(bool(x) and x not in ts for x in V.scaffold_hash)
    tn = set().union(*(node_types(s) for s in T.nodes[T.chemistry_analysis == "ok"]))
    rows["metal-node type"] = sum(d != "" and bool(node_types(s) - tn) for d, s in zip(V.dimensionality, V.nodes))
    tl = [smiles_set(s, " . ") for s in T.linkers_smiles[T.chemistry_analysis.isin(["ok", "timeout"])]]
    dl = [smiles_set(s, " . ") for s in V.linkers_smiles]
    uniq = sorted(set().union(*tl, *dl))
    with get_context("spawn").Pool(nproc) as pool:
        K = dict(pool.map(linker_key, uniq, chunksize=500))
    tk = {K[s] for x in tl for s in x}
    rows["linker"] = sum(bool({K[s] for s in x} - tk) for x in dl)
    N = pd.read_csv(NOV / "database_nets.csv", keep_default_na=False, dtype=str).set_index("sample_id")
    tnet = set(T.net_key) - {""}
    rows["topology"] = sum(k != "" and d != "" and int(d) >= 1 and k not in tnet
                           for k, d in zip(N.net_key.reindex(V.index, fill_value=""),
                                           N.net_dimensionality.reindex(V.index, fill_value="")))
    C = pd.read_csv(NOV / "copies.csv", dtype={"sample_id": str})
    hg = set(H.graph_hash) - {""}
    in_train = [k for k in V.index if V.at[k, "graph_hash"] in tg]
    in_held = [k for k in V.index if V.at[k, "graph_hash"] not in tg and V.at[k, "graph_hash"] in hg]
    same = lambda st: set(C.sample_id[(C.set == st) & (C.same_structure == 1)])  # noqa: E731
    rows["training: same bond graph"] = len(in_train)
    rows["training: same structure"] = len(set(in_train) & same("training"))
    rows["held-out: same bond graph"] = len(in_held)
    rows["held-out: same structure"] = len(set(in_held) & same("held-out"))
    print(f"Table 1: {n:,} relaxed-valid structures, {len(T):,} training and {len(H):,} held-out QMOF structures")
    for k, v in rows.items():
        print(f"  {k:28s} {v:8,d}  {100 * v / n:5.1f}%")
    meta = Q.set_index("qmof_id")
    print("Table S16: copies of held-out QMOF structures")
    held = C[(C.set == "held-out") & (C.same_structure == 1)]
    for _, r in held.sort_values("sample_id", key=lambda s: s.astype(int)).iterrows():
        if r.sample_id in in_held:
            m = meta.loc[r.qmof_id]
            print(f"  LM-{r.sample_id:8s} {V.at[r.sample_id, 'formula']:28s} {V.at[r.sample_id, 'n_atoms']:>4s} atoms  "
                  f"{r.qmof_id}  {m.get('name', '')}  synthesized {m.get('synthesized', '')}")
    W = pd.read_csv(NOV / "heldout_same_formula.csv", dtype={"sample_id": str})
    wm = W[W.same_structure == 1]
    print(f"Wider search: {len(W):,} same-formula pairs, {len(wm)} matches "
          f"({len(set(wm.sample_id) - set(in_held))} not among the bond-graph matches: "
          + ", ".join(f"LM-{a} = {q}" for a, q in zip(wm.sample_id, wm.qmof_id) if a not in in_held) + ")")
    return rows


def _alarm(signum, frame):
    raise TimeoutError


def _struct(Z, frac, L):
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice(np.asarray(L, float)), [int(z) for z in Z], np.mod(np.asarray(frac, float), 1.0))


G = {}


def _match(pair):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    a, q, st = pair
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        ok = int(bool(StructureMatcher().fit(_struct(*G["db"][a]), _struct(*G["qmof"][q]))))
    except TimeoutError:
        ok = -1
    finally:
        signal.alarm(0)
    return {"sample_id": int(a), "qmof_id": q, "set": st, "same_structure": ok}


def reduced(Z):
    from pymatgen.core import Composition, Element

    return Composition({Element.from_Z(int(z)): c for z, c in Counter(int(z) for z in Z).items()}).reduced_formula


def copies(out, same_formula=False, nproc=64):
    from ase.io.cif import parse_cif
    from pymatgen.core import Composition

    from loopmof.geometry import lattice_matrix

    P = pd.read_csv(PROPS, keep_default_na=False, dtype=str,
                    usecols=["sample_id", "relaxed_valid", "graph_hash", "formula"])
    V = P[P.relaxed_valid == "1"].set_index("sample_id")
    ids = sorted(V.index, key=int)
    Q = pd.read_csv(QMOF, keep_default_na=False, dtype=str)
    S = pickle.load(open(DATA / "qmof-split" / "qmof_structures.pkl", "rb"))
    if same_formula:
        held = defaultdict(list)
        for q in Q.qmof_id[Q.split != "train"]:
            held[reduced(S[q]["Z"])].append(q)
        pairs = [(k, q, "held-out") for k in ids for q in held.get(Composition(V.at[k, "formula"]).reduced_formula, [])]
    else:
        tg, hg = defaultdict(list), defaultdict(list)
        for q, h, sp in zip(Q.qmof_id, Q.graph_hash, Q.split):
            if h:
                (tg if sp == "train" else hg)[h].append(q)
        gh = V.graph_hash
        pairs = [(k, q, "training") for k in ids if gh[k] in tg for q in tg[gh[k]]]
        pairs += [(k, q, "held-out") for k in ids if gh[k] not in tg and gh[k] in hg for q in hg[gh[k]]]
    want = {p[0] for p in pairs}
    G["db"] = {}
    with tarfile.open(DATA / "loopmof-database" / "structures_cif.tar.gz") as tf:
        for m in tf:
            kind, f = m.name.split("/")
            if kind == "relaxed" and f[:-4] in want:
                a = next(iter(parse_cif(io.StringIO(tf.extractfile(m).read().decode())))).get_unsymmetrized_structure()
                G["db"][f[:-4]] = (a.get_atomic_numbers(), a.get_scaled_positions(wrap=False), np.array(a.get_cell()))
    G["qmof"] = {q: (S[q]["Z"], S[q]["frac"], lattice_matrix(np.asarray(S[q]["params"], float)))
                 for q in {p[1] for p in pairs}}
    with get_context("fork").Pool(nproc) as pool:
        R = pd.DataFrame(pool.map(_match, pairs, chunksize=2))
    R.to_csv(out, index=False)
    print(f"{len(R)} pairs: {int((R.same_structure == 1).sum())} matches, {int((R.same_structure < 0).sum())} timeouts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("report", "copies"))
    ap.add_argument("out", nargs="?")
    ap.add_argument("--same-formula", action="store_true")
    ap.add_argument("--nproc", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "report":
        report(a.nproc)
    else:
        copies(a.out, a.same_formula, a.nproc)


if __name__ == "__main__":
    main()
