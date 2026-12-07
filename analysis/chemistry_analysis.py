"""The chemistry analysis behind the building-block and pore columns of the database (SI Section S7, Table S15).

    python analysis/chemistry_analysis.py STRUCTURES OUT.csv [--ids IDS] [--nproc 64] [--timeout 60]

STRUCTURES is a structures.tar.gz (its relaxed structures; the database's is data/loopmof-database/structures_cif.tar.gz,
and --ids keeps the listed keys) or a pickle of records {"key", "name", "dec"} used as given. For each structure, under
the bond rule of loopmof/bonds.py, OUT.csv gives the columns of data/loopmof-database/properties.csv:
  metals                  the metal elements
  dimensionality          periodicity of the largest bonded component (0 molecule, 1 chain, 2 layer, 3 framework)
  nodes                   the metal nodes as "class elements", joined by "; ". Two metals belong to one node when they
                          share a bridging atom, bind two bonded donor atoms, or bind two oxygens of one carboxylate,
                          phosphonate or sulfonate group. A node is classed by its periodicity (rod, inorganic layer,
                          3D inorganic) or else by its metals and bridges (single metal, dimer, paddlewheel-like dimer,
                          M3(mu3-O) trimer, M4(mu4-O), M6(mu3-O) (UiO-type), Mn cluster)
  linkers_smiles          the carbon-containing non-metal components bound to a metal, as SMILES with bond orders and
                          charge from the connectivity (RDKit rdDetermineBonds, the smallest |charge| giving a closed
                          shell), joined by " . "
  density_g_per_cm3
  lcd_A, pld_A            largest included sphere and pore-limiting diameter on a 0.3 A grid with van der Waals radii,
                          mapped linearly onto the Zeo++ scale (the map fitted on 1,000 held-out QMOF structures)
  void_fraction           share of the cell outside every van der Waals sphere
  n2_accessible_fraction  share of the cell where an N2 probe (1.82 A) fits
A structure whose linker step takes longer than --timeout s keeps its other columns (chemistry_timeout = 1). In the
database, linker SMILES that RDKit could not build were taken from the chemistry check's Lewis structures.
"""
import argparse
import io
import pickle
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
LCD_MAP = (1.0020415204089415, 0.1800437253591888)        # Zeo++ LCD = a x grid LCD + b
PLD_MAP = (0.9956913470832219, 0.31878023262112165)       # Zeo++ PLD = a x grid PLD + b
MAX_HEAVY = 60


def adjacency(L, frac, Z):
    from loopmof.bonds import bond_graph

    g = bond_graph(np.asarray(L, float), np.mod(np.asarray(frac, float), 1.0), np.asarray(Z))
    adj = [[] for _ in range(len(Z))]
    for i, j, n in zip(g["i"].tolist(), g["j"].tolist(), g["n"].tolist()):
        adj[i].append((j, tuple(n)))
    return adj


def components(mask, adj):
    """Connected components of the atoms in mask, with image offsets and periodicity rank."""
    N = len(adj)
    comp = -np.ones(N, int)
    off = np.zeros((N, 3), int)
    out = []
    for s in range(N):
        if not mask[s] or comp[s] >= 0:
            continue
        c = len(out)
        comp[s] = c
        q, wind, mem = [s], [], [s]
        while q:
            u = q.pop()
            for v, n in adj[u]:
                if not mask[v]:
                    continue
                ov = off[u] + np.asarray(n)
                if comp[v] < 0:
                    comp[v], off[v] = c, ov
                    q.append(v)
                    mem.append(v)
                elif np.any(ov - off[v] != 0):
                    wind.append(ov - off[v])
        out.append({"atoms": sorted(mem), "rank": int(np.linalg.matrix_rank(np.array(wind))) if wind else 0})
    return comp, off, out


class UF:
    """Union-find with lattice offsets (rel = position of x relative to its parent) and the windings of each root."""

    def __init__(self, n):
        self.p = list(range(n))
        self.o = [np.zeros(3, int) for _ in range(n)]
        self.w = {}

    def find(self, x):
        o = np.zeros(3, int)
        while self.p[x] != x:
            o = o + self.o[x]
            x = self.p[x]
        return x, o

    def union(self, a, b, rel):
        """b sits at a + rel (lattice vector)."""
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            w = oa + rel - ob
            if np.any(w != 0):
                self.w.setdefault(ra, []).append(w)
            return
        self.p[rb] = ra
        self.o[rb] = oa + rel - ob
        self.w.setdefault(ra, []).extend(self.w.pop(rb, []))

    def rank(self, root):
        w = self.w.get(root, [])
        return int(np.linalg.matrix_rank(np.array(w))) if w else 0


def to_smiles(Zs, edges):
    """SMILES (hydrogens implicit) of a finite molecular graph with bond orders and charge from the connectivity."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds

    RDLogger.DisableLog("rdApp.*")
    if sum(1 for z in Zs if z > 1) > MAX_HEAVY:
        return None
    for q in (0, -1, -2, -3, -4, -5, -6, -7, -8, 1, 2, 3):
        rw = Chem.RWMol()
        for z in Zs:
            a = Chem.Atom(int(z))
            a.SetNoImplicit(True)
            rw.AddAtom(a)
        for i, j in edges:
            rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        m = rw.GetMol()
        try:
            rdDetermineBonds.DetermineBondOrders(m, charge=q, allowChargedFragments=True, embedChiral=False)
            if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
                continue
            Chem.SanitizeMol(m)
            return Chem.MolToSmiles(Chem.RemoveHs(m))
        except Exception:  # noqa: BLE001
            continue
    return None


def porosity(L, frac, Z, spacing=0.3):
    """LCD, PLD (A, on the grid), void and N2-accessible fractions."""
    from pymatgen.core import Element
    from scipy import ndimage
    from scipy.spatial import cKDTree

    L = np.asarray(L, float)
    frac = np.mod(np.asarray(frac, float), 1.0)
    rad = np.array([Element.from_Z(int(z)).van_der_waals_radius or 2.0 for z in Z], float)
    vol = abs(np.linalg.det(L))
    dperp = vol / np.array([np.linalg.norm(np.cross(L[1], L[2])), np.linalg.norm(np.cross(L[2], L[0])),
                            np.linalg.norm(np.cross(L[0], L[1]))])
    reps = np.ceil(14.0 / dperp).astype(int)
    imgs = np.array(np.meshgrid(*[np.arange(-r, r + 1) for r in reps], indexing="ij")).reshape(3, -1).T
    pos = ((frac[None] + imgs[:, None]).reshape(-1, 3)) @ L
    prad = np.tile(rad, len(imgs))
    tree = cKDTree(pos)
    ng = np.maximum(np.ceil(np.linalg.norm(L, axis=1) / spacing).astype(int), 4)
    gf = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n for n in ng], indexing="ij"), -1).reshape(-1, 3)
    d, idx = tree.query(gf @ L, k=min(12, len(pos)))
    surf = (d - prad[idx]).min(1).reshape(ng)

    def perc(r):
        lab, n = ndimage.label(surf >= r)
        if n == 0:
            return 0
        uf = UF(n + 1)
        for ax in range(3):
            a, b = np.take(lab, -1, axis=ax), np.take(lab, 0, axis=ax)
            m = (a > 0) & (b > 0)
            e = np.zeros(3, int)
            e[ax] = 1
            for x, y in set(zip(a[m].tolist(), b[m].tolist())):
                uf.union(x, y, e)
        return max((uf.rank(uf.find(k)[0]) for k in range(1, n + 1)), default=0)

    lcd = 2 * max(float(surf.max()), 0.0)
    lo, hi = 0.0, max(float(surf.max()), 0.0)
    if perc(0.0) == 0:
        pld = 0.0
    else:
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if perc(mid) > 0 else (lo, mid)
        pld = 2 * lo
    return {"lcd": lcd, "pld": pld, "void": float((surf > 0).mean()), "n2_frac": float((surf >= 1.82).mean())}


def node_class(rank, n, muO, ncarb):
    if rank == 1:
        return "rod (1D)"
    if rank == 2:
        return "inorganic layer (2D)"
    if rank == 3:
        return "3D inorganic"
    if n == 1:
        return "single metal"
    if n == 2 and ncarb >= 3 and not muO:
        return "paddlewheel-like dimer"
    if n == 2:
        return "dimer"
    if n == 3 and muO.get(3, 0) >= 1:
        return "M3(mu3-O) trimer"
    if n == 4 and muO.get(4, 0) >= 1:
        return "M4(mu4-O)"
    if n == 6 and muO.get(3, 0) >= 4:
        return "M6(mu3-O) (UiO-type)"
    return f"M{n} cluster"


def analyse(item, send_partial=None):
    from pymatgen.core import Composition, Element

    from loopmof.bonds import METALS

    key, name, Z, frac, L = item
    Z = np.asarray(Z, int)
    frac = np.mod(np.asarray(frac, float), 1.0)
    L = np.asarray(L, float)
    out = {"key": key, "name": name}
    try:
        comp = Composition({Element.from_Z(int(z)).symbol: c for z, c in Counter(Z.tolist()).items()})
        out["metals"] = tuple(sorted(Element.from_Z(int(z)).symbol for z in set(Z.tolist()) if METALS[z]))
        out["density"] = float(comp.weight) / abs(np.linalg.det(L)) * 1.66054
        out.update(porosity(L, frac, Z))
        adj = adjacency(L, frac, Z)
        _, _, allc = components(np.ones(len(Z), bool), adj)
        out["dim"] = max(allc, key=lambda c: len(c["atoms"]))["rank"]
        met = np.asarray([bool(METALS[z]) for z in Z])
        donor = np.asarray([(not met[a]) and any(met[v] for v, _ in adj[a]) for a in range(len(Z))])
        uf = UF(len(Z))
        for a in range(len(Z)):
            if met[a]:
                for v, n in adj[a]:
                    if met[v]:
                        uf.union(a, v, np.asarray(n))
                continue
            ms = [(v, np.asarray(n)) for v, n in adj[a] if met[v]]
            for (m1, n1), (m2, n2) in zip(ms, ms[1:]):
                uf.union(m1, m2, n2 - n1)
            if donor[a]:
                for b, nab in adj[a]:
                    if b > a and donor[b] and not met[b]:
                        mb = [(v, np.asarray(n)) for v, n in adj[b] if met[v]]
                        if ms and mb:
                            uf.union(ms[0][0], mb[0][0], np.asarray(nab) + mb[0][1] - ms[0][1])
            if Z[a] in (6, 15, 16):
                od = [(b, np.asarray(n)) for b, n in adj[a] if Z[b] == 8 and donor[b]]
                for (x, nx), (y, ny) in zip(od, od[1:]):
                    mx = [(v, np.asarray(n)) for v, n in adj[x] if met[v]]
                    my = [(v, np.asarray(n)) for v, n in adj[y] if met[v]]
                    if mx and my:
                        uf.union(mx[0][0], my[0][0], (ny + my[0][1]) - (nx + mx[0][1]))
        roots = {}
        for a in np.nonzero(met)[0]:
            roots.setdefault(uf.find(int(a))[0], []).append(int(a))
        nodes = []
        for r, ms in roots.items():
            mset = set(ms)
            muO = Counter()
            for a in range(len(Z)):
                if Z[a] == 8 and not met[a] and not any(Z[v] == 6 for v, _ in adj[a]):
                    k = sum(1 for v, _ in adj[a] if v in mset)
                    if k >= 2:
                        muO[k] += 1
            ncarb = sum(1 for a in range(len(Z)) if Z[a] == 6 and
                        sum(1 for b, _ in adj[a] if Z[b] == 8 and any(v in mset for v, _ in adj[b])) >= 2)
            els = "".join(f"{e}{c if c > 1 else ''}" for e, c in
                          sorted(Counter(Element.from_Z(int(Z[m])).symbol for m in ms).items()))
            nodes.append(f"{node_class(uf.rank(r), len(ms), muO, ncarb)} {els}")
        out["nodes"] = nodes
        if send_partial is not None:
            send_partial(out)
        _, _, nm = components(~met, adj)
        links = []
        for c in nm:
            at = c["atoms"]
            if c["rank"] > 0 or not any(Z[a] == 6 for a in at) or not any(donor[a] for a in at):
                continue
            idx = {a: k for k, a in enumerate(at)}
            edges = sorted({(min(idx[a], idx[b]), max(idx[a], idx[b])) for a in at for b, _ in adj[a]
                            if b in idx and b != a})
            smi = to_smiles([Z[a] for a in at], edges)
            if smi:
                links.append(smi)
        out["linkers"] = links
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def _worker(conn):
    while True:
        msg = conn.recv()
        if msg is None:
            break
        i, item = msg
        res = analyse(item, send_partial=lambda o, i=i: conn.send(("partial", i, dict(o))))
        conn.send(("final", i, res))


def run_items(items, nproc, timeout=60):
    """A process pool that kills a task after `timeout` s; a killed task keeps its record up to the linker step."""
    import multiprocessing as mp
    from multiprocessing.connection import wait

    ctx = mp.get_context("fork")
    out, partial = [None] * len(items), {}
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

    workers = []
    for _ in range(min(nproc, len(items))):
        w = start()
        give(w)
        workers.append(w)
    while any(w["i"] is not None for w in workers):
        ready = wait([w["c"] for w in workers if w["i"] is not None], timeout=1.0)
        for w in workers:
            if w["i"] is None or w["c"] not in ready:
                continue
            while w["i"] is not None and w["c"].poll():
                kind, i, res = w["c"].recv()
                if kind == "partial":
                    partial[i] = res
                else:
                    out[i] = res
                    give(w)
        now = time.time()
        for k, w in enumerate(workers):
            if w["i"] is not None and now - w["t"] > timeout:
                i = w["i"]
                w["p"].kill()
                w["p"].join()
                rec = dict(partial.get(i) or {"key": items[i][0], "name": items[i][1]})
                rec["error"] = "chemistry timeout" if i in partial else "timeout"
                out[i] = rec
                workers[k] = start()
                give(workers[k])
    for w in workers:
        try:
            w["c"].send(None)
        except (BrokenPipeError, OSError):
            pass
        w["p"].join(timeout=5)
    return out


def structures(src, ids=None):
    from ase.io.cif import parse_cif

    src = Path(src)
    if src.suffix == ".pkl":
        return [(int(r["key"]), r.get("name", ""), r["dec"]["Z"], r["dec"]["frac"], r["dec"]["lattice"])
                for r in pickle.load(open(src, "rb")) if r.get("dec") is not None and (ids is None or int(r["key"]) in ids)]
    out = []
    with tarfile.open(src) as tf:
        for m in tf:
            kind, f = m.name.split("/")
            k = int(f[:-4])
            if kind == "relaxed" and (ids is None or k in ids):
                a = next(iter(parse_cif(io.StringIO(tf.extractfile(m).read().decode())))).get_unsymmetrized_structure()
                out.append((k, "", a.get_atomic_numbers(), a.get_scaled_positions(wrap=False), np.array(a.get_cell())))
    return sorted(out, key=lambda x: x[0])


def row(r):
    out = {"key": r["key"]}
    if "lcd" in r:
        out.update(metals=" ".join(sorted(set(r.get("metals") or ()))), nodes="; ".join(sorted(set(r.get("nodes") or []))),
                   linkers_smiles=" . ".join(sorted(set(r.get("linkers") or []))),
                   dimensionality=int(r["dim"]) if r.get("dim") is not None else None,
                   density_g_per_cm3=round(float(r["density"]), 4),
                   lcd_A=round(float(np.polyval(LCD_MAP, r["lcd"])), 3), pld_A=round(float(np.polyval(PLD_MAP, r["pld"])), 3),
                   void_fraction=round(float(r["void"]), 4), n2_accessible_fraction=round(float(r["n2_frac"]), 4))
    out["chemistry_timeout"] = int(r.get("error") == "chemistry timeout")
    out["error"] = r.get("error", "") if r.get("error") != "chemistry timeout" else ""
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structures")
    ap.add_argument("out")
    ap.add_argument("--ids", default="")
    ap.add_argument("--nproc", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=60)
    a = ap.parse_args()
    ids = {int(x) for x in open(a.ids).read().split()} if a.ids else None
    res = run_items(structures(a.structures, ids), a.nproc, a.timeout)
    D = pd.DataFrame([row(r) for r in res])
    D["dimensionality"] = D["dimensionality"].astype("Int64")
    D.to_csv(a.out, index=False)
    print(f"{len(D)} structures -> {a.out}; chemistry timeouts {int(D.chemistry_timeout.sum())}, "
          f"errors {int((D.error != '').sum())}")


if __name__ == "__main__":
    main()
