"""Where the chemistry fails: the molecule census of SI Section S5 and Figure 6b.

    python analysis/molecule_census.py census STRUCTURES OUT.pkl [--ids IDS] [--nproc 64]
    python analysis/molecule_census.py fix STRUCTURES CENSUS.pkl OUT.pkl [--nproc 64]
    python analysis/molecule_census.py report [DIR]

census: the functions of the chemistry check (loopmof/chemistry.py) applied to every non-metal component of each
structure. STRUCTURES is a structures.tar.gz (its relaxed structures; --ids keeps the listed keys, e.g. the relaxed-valid
sample ids of the database), a pickle of records {"key", "name", "dec"} used as given, or qmof-split:train (the QMOF
training structures). Per structure: the metals, the charge of hydrogen-only fragments `fq`, and per distinct component
  k, sk     key (single-bond skeleton with hydrogen counts) and skeleton without hydrogens (None for a polymeric one)
  b, c      bound to a metal, contains carbon;  nh, h  heavy atoms, hydrogens;  rk  periodicity;  m  multiplicity
  f, rg     formula; rings as (size, number of non-carbon atoms)
  st        "ok", "polymeric" or why the component has no valid Lewis structure (infeasible, unstable group (...),
            ring N charge outside an aromatic ring, element outside ..., timeout)
  ok:     qa, qm (natural charges), A (feasible charges), smi, sa (SMILES and SA score of carbon components)
  not ok: un, the atoms that need unusual states for a Lewis structure, each (element, charge, valence, heavy degree,
          hydrogens, metal-bound, heavy neighbours, ring sizes); smi
and whether the natural charges can balance the metals in their common oxidation states (`bal`).
fix: for each structure with a component without a valid structure, each such component again with one hydrogen
added to (`plus`) or removed from (`minus`) each heavy atom in turn: the sites that give it a valid structure.

report: from DIR (default data/experiments/analyses/molecule-census): census_training.pkl, census_database.pkl,
census_qmof_heldout.pkl, census_given_composition_and_cell.pkl, fix_database.pkl, database_imbalance.csv (the
hydrogen-move diagnosis of the chemistry check for the structures whose molecules do not balance), with the flags of
data/loopmof-database/properties.csv and the outcomes of the runs qmof-heldout-3000 and given-composition-and-cell.
Molecules are the distinct finite components of each structure; a molecule is known when its key occurs among the
training structures, has a new hydrogen pattern when only its skeleton does, and is new otherwise.
Regenerated from the released CIF files, every verdict and molecule key is the same; where several Lewis structures or
sets of unusual atoms are equally good, the solver may pick another (SMILES, SA score, the unusual atoms listed).
"""
import argparse
import io
import pickle
import sys
import tarfile
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
DATA = CODE.parent / "data"
DIR = DATA / "experiments" / "analyses" / "molecule-census"
NOV = ("known", "known skeleton, new hydrogen pattern", "new skeleton")
CHK = {"passes": "plausible", "a linker with SA score above 4.5": "linker SA > 4.5",
       "charges do not balance the metals": "charge imbalance",
       "a component without a closed-shell Lewis structure": "no closed-shell Lewis",
       "polymeric non-metal component": "periodic organic chain",
       "only Lewis structures with an unstable group": "unstable group"}
SIGMA, NEFF, GRID = 0.10, 40.0, np.arange(10, 501, 2)
BINS = ((1, 50), (51, 100), (101, 150), (151, 250), (251, 500))


# ------------------------------------------------------------------------------------------------------------ census
def skeleton(P, c):
    from rdkit import Chem

    Z, adj, heavy = P["Z"], P["adj"], P["heavy"]
    idx = {a: k for k, a in enumerate(c["hv"])}
    rw = Chem.RWMol()
    for a in c["hv"]:
        at = Chem.Atom(int(Z[a]))
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    for a in c["hv"]:
        for b, _ in adj[a]:
            if heavy[b] and a < b and b in idx and rw.GetBondBetweenAtoms(idx[a], idx[b]) is None:
                rw.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(m)


def formula(P, c):
    from pymatgen.core import Element

    n = Counter(Element.from_Z(int(P["Z"][a])).symbol for a in c["hv"])
    if c["hs"]:
        n["H"] = len(c["hs"])
    return "".join(f"{e}{n[e] if n[e] > 1 else ''}" for e in sorted(n, key=lambda e: (e != "C", e != "H", e)))


def census(item):
    from pymatgen.core import Element

    from loopmof import chemistry as cx

    key, name, Z, frac, L, extra = item
    t0 = time.time()
    out = {"key": key, "name": name, "N": len(Z), **extra, "status": "ok"}
    try:
        P = cx.prepare(Z, frac, L)
        Zs, adj, heavy = P["Z"], P["adj"], P["heavy"]
        sym = lambda a: Element.from_Z(int(Zs[a])).symbol  # noqa: E731
        out["metals"] = {int(z): int(n) for z, n in P["metals"].items()}
        fq = cx.hydrogen_only(P)
        out["fq"] = fq
        comps = [c for c in P["comps"] if c["hv"]]
        out["n_inst"] = len(comps)
        table, order = {}, []
        for c in comps:
            if c["rank"] > 0:
                k = ("POLY", formula(P, c), bool(c["bound"]))
                if k not in table:
                    table[k] = {"k": None, "sk": None, "b": bool(c["bound"]), "c": bool(c["carbon"]), "nh": len(c["hv"]),
                                "h": len(c["hs"]), "rk": int(c["rank"]), "m": 0, "f": k[1], "st": "polymeric"}
                    order.append(k)
                table[k]["m"] += 1
                continue
            k = cx.comp_key(P, c)
            if k in table:
                table[k]["m"] += 1
                continue
            rings = cx.ring_info(Zs, c["hv"], adj, heavy)
            e = {"k": k[0], "sk": skeleton(P, c), "b": bool(k[1]), "c": bool(c["carbon"]), "nh": len(c["hv"]),
                 "h": len(c["hs"]), "rk": 0, "m": 1, "f": formula(P, c),
                 "rg": [(len(at), int(sum(int(Zs[a]) != 6 for a in at))) for at, _ in rings]}
            res, why = cx.natural(P, c)
            if res is not None:
                e["st"] = "ok"
                e["qa"], e["qm"] = int(res["arom"][0]), int(res["minq"][0])
                e["A"] = sorted((int(q), int(n)) for q, n in res["A"].items())
                if c["carbon"]:
                    rec = cx.molecule(P, c, res["arom"][1], sa=True)
                    e["smi"], e["sa"], e["san"] = rec["smiles"], rec["sa"], bool(rec["sanitized"])
            else:
                e["st"] = str(why)
                if why not in ("timeout",) and not str(why).startswith("element outside"):
                    b = cx.Model(P, [c], broad=True, w_arom=1.0).solve()
                    e["broad"] = bool(b["ok"])
                    if b["ok"]:
                        ratom = {}
                        for at, _ in rings:
                            for a in at:
                                ratom.setdefault(a, []).append(len(at))
                        e["un"] = [(s, int(q), int(v), int(d), int(h), bool(mb),
                                    "".join(sorted(sym(x) for x, _ in adj[a] if heavy[x])), tuple(sorted(ratom.get(a, []))))
                                   for a, s, q, v, d, h, mb in b["unusual"]]
                        e["smi"] = cx.molecule(P, c, b, sa=False)["smiles"]
            table[k] = e
            order.append(k)
        out["comps"] = [table[k] for k in order]
        ents = out["comps"]
        if fq is None or any(e["st"] != "ok" for e in ents):
            out["bal"] = None
        else:
            S = {int(fq) + sum(e["m"] * e["qa"] for e in ents)}
            for e in ents:
                if e["qm"] != e["qa"]:
                    S |= {s + e["m"] * (e["qm"] - e["qa"]) for s in S}
            for z, n in P["metals"].items():
                ox = cx.ox_states(Element.from_Z(int(z)).symbol)
                S = {s + int(n) * int(o) for s in S for o in ox}
            out["bal"] = 0 in S
            out["rpos"] = min((s for s in S if s > 0), default=None)
            out["rneg"] = max((s for s in S if s < 0), default=None)
    except Exception as ex:  # noqa: BLE001
        out["status"] = f"error {type(ex).__name__}: {ex}"[:200]
    out["t"] = round(time.time() - t0, 2)
    return out


def distances(P, c):
    """Bonds between heavy atoms of the component to the nearest metal-bound atom."""
    adj, heavy, mb = P["adj"], P["heavy"], P["mb"]
    hv = set(c["hv"])
    d = {a: 0 for a in hv if mb[a]}
    q = deque(d)
    while q:
        a = q.popleft()
        for b, _ in adj[a]:
            if heavy[b] and b in hv and b not in d:
                d[b] = d[a] + 1
                q.append(b)
    return d


def fix(item):
    from pymatgen.core import Element

    from loopmof import chemistry as cx

    key, name, Z, frac, L, extra = item
    t0 = time.time()
    out = {"key": key, "status": "ok"}
    try:
        P = cx.prepare(Z, frac, L)
        Zs = P["Z"]
        sym = lambda a: Element.from_Z(int(Zs[a])).symbol  # noqa: E731
        comps = [c for c in P["comps"] if c["hv"]]
        mols, seen = [], {}
        for c in comps:
            if c["rank"] > 0:
                continue
            k = cx.comp_key(P, c)
            if k in seen:
                if seen[k] is not None:
                    seen[k]["m"] += 1
                continue
            res, why = cx.natural(P, c)
            if res is not None:
                seen[k] = None
                continue
            e = {"k": k[0], "st": str(why), "nh": len(c["hv"]), "c": bool(c["carbon"]), "b": bool(c["bound"]), "m": 1}
            seen[k] = e
            mols.append(e)
            if why == "timeout" or str(why).startswith("element outside"):
                continue
            dist = distances(P, c)
            una = set()
            b = cx.Model(P, [c], broad=True, w_arom=1.0).solve()
            if b["ok"]:
                una = {u[0] for u in b["unusual"]}
                e["un"] = [(u[1], dist.get(u[0])) for u in b["unusual"]]
            plus, minus = [], []
            for a in c["hv"]:
                h = int(P["h0"][a])
                if h + 1 <= cx.HMAX.get(int(Zs[a]), 0):
                    P["h0"][a] = h + 1
                    if cx.natural(P, c)[0] is not None:
                        plus.append((sym(a), a in una, dist.get(a)))
                if h >= 1:
                    P["h0"][a] = h - 1
                    if cx.natural(P, c)[0] is not None:
                        minus.append((sym(a), a in una, dist.get(a)))
                P["h0"][a] = h
            e["plus"], e["minus"] = plus, minus
        out["mols"] = mols
    except Exception as ex:  # noqa: BLE001
        out["status"] = f"error {type(ex).__name__}: {ex}"[:200]
    out["t"] = round(time.time() - t0, 2)
    return out


def _cif_atoms(text):
    from ase.io.cif import parse_cif

    a = next(iter(parse_cif(io.StringIO(text)))).get_unsymmetrized_structure()
    return a.get_atomic_numbers(), a.get_scaled_positions(wrap=False), np.array(a.get_cell())


def items(src, ids=None):
    """(key, name, Z, frac, lattice, {}) for every structure of a source (see the module docstring)."""
    if src == "qmof-split:train":
        from loopmof.data import split_ids, structures
        from loopmof.geometry import lattice_matrix

        S = structures()
        return [(k, q, S[q]["Z"], S[q]["frac"], lattice_matrix(np.asarray(S[q]["params"], float)), {})
                for k, q in enumerate(split_ids("train", 500)) if ids is None or k in ids]
    src = Path(src)
    if src.suffix == ".pkl":
        return [(int(r["key"]), r.get("name", ""), r["dec"]["Z"], r["dec"]["frac"], r["dec"]["lattice"], {})
                for r in pickle.load(open(src, "rb")) if r.get("dec") is not None and (ids is None or int(r["key"]) in ids)]
    names = {}
    oc = src.parent / "outcomes.csv"
    if oc.exists():
        names = dict(zip(*pd.read_csv(oc, usecols=["key", "name"]).values.T))
    out = []
    with tarfile.open(src) as tf:
        for m in tf:
            kind, f = m.name.split("/")
            k = int(f[:-4])
            if kind == "relaxed" and (ids is None or k in ids):
                out.append((k, names.get(k, ""), *_cif_atoms(tf.extractfile(m).read().decode()), {}))
    return sorted(out, key=lambda x: x[0])


# ------------------------------------------------------------------------------------------------------------ report
def load(name, d):
    return pickle.load(open(Path(d) / name, "rb"))


def pc(x):
    return f"{100 * x:.1f}%"


def report(d=DIR):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    G = pd.read_csv(DATA / "loopmof-database" / "properties.csv", low_memory=False,
                    usecols=["sample_id", "relaxed_valid", "plausible", "chemistry_check"]).set_index("sample_id")
    TR = load("census_training.pkl", d)
    DB = {r["key"]: r for r in load("census_database.pkl", d)}
    RE = {r["key"]: r for r in load("census_qmof_heldout.pkl", d)}
    B1 = {r["key"]: r for r in load("census_given_composition_and_cell.pkl", d)}
    VK, VS = set(), set()
    for r in TR:
        for e in r.get("comps", []):
            if e["st"] != "polymeric":
                VK.add(e["k"])
                VS.add(e["sk"])

    def nov(e):
        return NOV[0] if e["k"] in VK else NOV[1] if e["sk"] in VS else NOV[2]
    out = {"vocabulary": len(VK)}
    print(f"training vocabulary: {len(VK):,} molecules on {len(VS):,} skeletons ({len(TR):,} structures)")

    # molecules by novelty (carbon-containing, distinct per structure): n, without a closed-shell Lewis structure
    def by_novelty(records):
        T = {n: [0, 0] for n in NOV}
        for r in records:
            if r.get("status") != "ok":
                continue
            for e in r["comps"]:
                if e["st"] == "polymeric" or not e["c"]:
                    continue
                lew = e["st"] != "ok" and not e["st"].startswith("unstable group")
                T[nov(e)][0] += 1
                T[nov(e)][1] += lew
        return T
    Tdb, Tre = by_novelty(DB.values()), by_novelty(RE.values())
    n_all = sum(v[0] for v in Tdb.values())
    new = [Tdb[NOV[1]][0] + Tdb[NOV[2]][0], Tdb[NOV[1]][1] + Tdb[NOV[2]][1]]
    rnew = [Tre[NOV[1]][0] + Tre[NOV[2]][0], Tre[NOV[1]][1] + Tre[NOV[2]][1]]
    print("organic molecules of the relaxed-valid database structures: " + ", ".join(
        f"{n} {pc(Tdb[n][0] / n_all)}" for n in NOV) + f"; new (new skeleton or hydrogen pattern) {pc(new[0] / n_all)}")
    print(f"  without a closed-shell Lewis structure: new {new[1]:,} / {new[0]:,} = {pc(new[1] / new[0])}, known "
          f"{Tdb[NOV[0]][1]:,} / {Tdb[NOV[0]][0]:,} = {pc(Tdb[NOV[0]][1] / Tdb[NOV[0]][0])}; held-out QMOF molecules absent "
          f"from training {rnew[1]:,} / {rnew[0]:,} = {pc(rnew[1] / max(rnew[0], 1))}")
    out["molecules"] = {"database": Tdb, "qmof_heldout": Tre}

    # structures by their organic molecules: all known / with a new one (no periodic organic chain, an organic molecule)
    def group(r):
        if r is None or r.get("status") != "ok" or any(e["st"] == "polymeric" for e in r["comps"]):
            return None
        org = [e for e in r["comps"] if e["c"]]
        if not org:
            return None
        return "known" if all(e["k"] in VK for e in org) else "new"
    rv = G.relaxed_valid.fillna(0).astype(int) == 1
    D = pd.DataFrame([(k, r["N"], group(r), int(G.plausible.get(k, 0) == 1), CHK.get(G.chemistry_check.get(k), "other"))
                      for k, r in DB.items() if rv.get(k, False)], columns=["key", "N", "group", "ok", "cls"])
    Dg = D[D.group.notna()]
    o = pd.read_csv(DATA / "experiments/runs/given-composition-and-cell/outcomes.csv").set_index("key")
    Bv = [(group(r), int(o.at[k, "plausible"]), CHK.get(o.at[k, "chemistry_check"], "other"))
          for k, r in B1.items() if k in o.index and o.at[k, "relaxed_valid"] == 1]
    B = pd.DataFrame([x for x in Bv if x[0] is not None], columns=["group", "ok", "cls"])
    for name, X in (("database", Dg), ("composition and cell given", B)):
        kn = X[X.group == "known"]
        print(f"{name}: structures of known molecules only n {len(kn):,}, plausible {pc(kn.ok.mean())}, charge imbalance "
              f"{pc((kn.cls == 'charge imbalance').mean())}; with a new molecule n {(X.group == 'new').sum():,}, plausible "
              f"{pc(X[X.group == 'new'].ok.mean())}")
    for lo, hi in BINS:
        x = Dg[(Dg.N >= lo) & (Dg.N <= hi)]
        print(f"  {lo}-{hi} atoms: with a new molecule {pc((x.group == 'new').mean())} of {len(x):,} structures")

    # unusual atoms per molecule without a closed-shell Lewis structure
    nun = Counter()
    for r in DB.values():
        if r.get("status") != "ok":
            continue
        for e in r["comps"]:
            if e["st"] not in ("ok", "polymeric") and not e["st"].startswith("unstable group"):
                nun[min(len(e.get("un") or []), 4)] += 1
    print(f"molecules without a closed-shell Lewis structure: a single atom in an unusual state {pc(nun[1] / sum(nun.values()))}")

    # one hydrogen added
    F = load("fix_database.pkl", d)
    c = Counter()
    for r in F:
        if r.get("status") != "ok" or r["key"] not in DB:
            continue
        for e in r.get("mols", []):
            if "plus" in e and (e["st"] == "infeasible" or e["st"].startswith("ring N charge")):
                c["n"] += 1
                c["plus"] += bool(e["plus"])
    print(f"  one hydrogen added to one atom gives a closed-shell Lewis structure: {c['plus']:,} / {c['n']:,} = "
          f"{pc(c['plus'] / c['n'])}")

    # unusual-state atoms per atom, by element and ring membership
    envc = {}

    def envs(k):
        if k not in envc:
            cc = Counter()
            m = Chem.MolFromSmiles(k, sanitize=False)
            if m is not None:
                Chem.FastFindRings(m)
                for a in m.GetAtoms():
                    cc[(a.GetSymbol(), a.GetDegree(), a.IsInRing())] += 1
            envc[k] = cc
        return envc[k]

    def rates(records):
        tot, un = Counter(), Counter()
        for r in records:
            if r.get("status") != "ok":
                continue
            for e in r["comps"]:
                if e["st"] == "polymeric" or not e["c"]:
                    continue
                for (el, dg, rg), v in envs(e["k"]).items():
                    tot[(el, rg)] += v
                    tot[(el, "all")] += v
                    if el == "O" and dg == 1 and not rg:
                        tot[("O", "one neighbour")] += v
                for u in e.get("un") or []:
                    rg = bool(u[7])
                    un[(u[0], rg)] += 1
                    un[(u[0], "all")] += 1
                    if u[0] == "O" and u[3] == 1 and not rg:
                        un[("O", "one neighbour")] += 1
        return {k: un.get(k, 0) / v for k, v in tot.items()}
    Rdb = rates(r for k, r in DB.items() if rv.get(k, False))
    Rtr = rates(TR)
    lab = {("S", "all"): "S", ("O", True): "O in rings", ("N", False): "N outside rings", ("C", False): "C outside rings",
           ("C", True): "C in rings", ("O", "one neighbour"): "O with one heavy neighbour, outside rings"}
    print("unusual valence states per atom: " + ", ".join(f"{t} {100 * Rdb[k]:.2f}% (training {100 * Rtr.get(k, 0):.2f}%)"
                                                          for k, t in lab.items()))
    print(f"  largest training rate among these: {100 * max(Rtr.get(k, 0) for k in lab):.2f}%")

    # charge imbalance: balanced when hydrogens may move
    I = pd.read_csv(Path(d) / "database_imbalance.csv")
    unb = {k for k, r in DB.items() if r.get("status") == "ok" and r.get("bal") is False}
    I = I[I.sample_id.isin(unb)]
    mv = I.moveh == 1
    ch = I.changes[mv]
    s12 = ((ch == 1) | (ch == 2)).mean() + ((ch == 3) | (ch == 4)).mean()
    print(f"structures whose molecules have Lewis structures but do not balance: {len(unb):,}; balanced when hydrogens move "
          f"{pc(mv.mean())}, by one or two moved hydrogens {pc(s12)} of those: {pc(mv.mean() * s12)} of all")

    # Figure 6b: smoothed plausible share by atoms per cell
    def curve(N, ok):
        lx, ln = np.log(GRID)[:, None], np.log(np.asarray(N, float))[None, :]
        w = np.exp(-0.5 * ((ln - lx) / SIGMA) ** 2)
        sw = w.sum(1)
        p = (w * np.asarray(ok, float)[None, :]).sum(1) / np.maximum(sw, 1e-300)
        neff = sw ** 2 / np.maximum((w ** 2).sum(1), 1e-300)
        return [(int(x), float(100 * v), float(n)) for x, v, n, k in zip(GRID, p, neff, neff >= NEFF) if k]
    q = pd.read_csv(DATA / "experiments/runs/qmof-heldout-3000/outcomes.csv").set_index("key")
    R = pd.DataFrame([(q.at[k, "n_atoms"], int(q.at[k, "plausible"])) for k, r in RE.items()
                      if k in q.index and q.at[k, "relaxed_valid"] == 1 and group(r) is not None], columns=["N", "ok"])
    curves = {"known": curve(Dg.N[Dg.group == "known"], Dg.ok[Dg.group == "known"]),
              "new": curve(Dg.N[Dg.group == "new"], Dg.ok[Dg.group == "new"]), "qmof": curve(R.N, R.ok)}
    for k, cv in curves.items():
        print(f"Figure 6b {k}: {cv[0][0]}-{cv[-1][0]} atoms, " + ", ".join(f"{x}: {v:.1f}" for x, v, _ in cv
                                                                            if x in (20, 50, 100, 150, 200, 300, 400, 500)))
    out["curves"] = curves
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("census", "fix", "report"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--ids", default="")
    ap.add_argument("--nproc", type=int, default=64)
    a = ap.parse_args()
    if a.mode == "report":
        report(a.args[0] if a.args else DIR)
        return
    from loopmof import chemistry as cx

    ids = {int(x) for x in open(a.ids).read().split()} if a.ids else None
    if a.mode == "census":
        its, outp = items(a.args[0], ids), a.args[1]
        res = cx.run_pool(its, a.nproc, timeout=600.0, fn=census)
    else:
        bad = {r["key"] for r in pickle.load(open(a.args[1], "rb")) if r.get("status") == "ok"
               and any(e["st"] not in ("ok", "polymeric") for e in r.get("comps", []))}
        its, outp = [x for x in items(a.args[0], ids) if x[0] in bad], a.args[2]
        res = cx.run_pool(its, a.nproc, timeout=900.0, fn=fix)
    pickle.dump(res, open(outp, "wb"))
    print(f"{len(res)} structures -> {outp}; status {dict(Counter(str(r.get('status'))[:30] for r in res))}")


if __name__ == "__main__":
    main()
