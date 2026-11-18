"""The chemistry check of plausibility: closed-shell Lewis structures, charge balance and synthetic accessibility.

A structure meets the three conditions of plausibility if
(1) every finite non-metal component (its hydrogens as given, each on its nearest bonded heavy non-metal atom) has a
    closed-shell Lewis structure with usual formal charges (usual_states): bond orders 1-3, triple bonds only between C
    and N atoms and never in a ring, halogens single except in the listed ions, every valence exact; S, Se and Te
    hypervalent only when bonded to O, N or a halogen; a ring N- or a ring N+ with a multiple bond in an aromatic ring;
    a carbon carrying two or more terminal O atoms without a double bond to C or N; and no unstable group (organic
    peroxide, O3 chain, gem-diolate, nitronate, cumulated double bonds at a carbon bonded to carbon, sulfenate,
    hypervalent S, Se or Te double-bonded to carbon, =CH2 on a ring atom);
(2) the components' natural charges balance the metals with one common oxidation state per metal element (pymatgen's
    common states and OX_EXTRA), identical components taking one charge. The natural charges of a component are the
    charge of its most aromatic Lewis structure (RDKit's aromaticity model; ties to the least charged) and its least
    charged feasible charge (ties to the most aromatic);
(3) every linker (a carbon-containing component bound to a metal) has an SA score of at most 4.5 (RDKit's sascorer on
    the neutralised Lewis structure of its chosen charge).
Polymeric non-metal components fail. Integer programs (scipy milp with HiGHS) give the feasible charges of a component
and its Lewis structure at each charge (the most Kekule-aromatic with the fewest formal charges). An H bonded only to
metals is a hydride, an H2 molecule is neutral, any other hydrogen-only fragment fails. For a failing structure, the
record gives diagnostics: the unusual atom states of components without a closed shell, and for unbalanced structures
the balance with ICSD oxidation states, with any feasible charge per component and with hydrogens free to move.
check() returns the record of one structure; chem_ok is the plausibility chemistry (conditions 1-3).
"""
import time
from collections import Counter

import numpy as np

OX_EXTRA = {"Cu": (1, 2), "Co": (2, 3), "Fe": (2, 3), "Mn": (2, 3, 4), "Ni": (2,), "Zn": (2,), "Cd": (2,), "Ag": (1,),
            "Pb": (2,), "Ln": (3,)}


def components(mask, adj):
    """Connected components of the atoms in mask (edges between them only), with image offsets and periodicity rank."""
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
                else:
                    w = ov - off[v]
                    if np.any(w != 0):
                        wind.append(w)
        out.append({"atoms": sorted(mem), "rank": int(np.linalg.matrix_rank(np.array(wind))) if wind else 0})
    return comp, off, out


def sa_score(mol):
    """SA score of the neutral (protonated) form (RDKit contrib sascorer; 1 easy .. 10 hard), or None."""
    import os
    import sys

    from rdkit import Chem, RDConfig
    from rdkit.Chem.MolStandardize import rdMolStandardize
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    try:
        neutral = rdMolStandardize.Uncharger().uncharge(Chem.RemoveHs(mol))
        sa = float(sascorer.calculateScore(neutral))
    except Exception:  # noqa: BLE001
        sa = None
    return sa


SA_MAX = 4.5
TLIM = 120.0                         # seconds per integer program
ADD = frozenset({"azide", "cyanide", "dicyanamide", "hexafluoro", "carbonyl", "perhalate", "acetylide"})
MULT = {5, 6, 7, 8, 14, 15, 16, 32, 33, 34, 52}          # may take a double bond
TRIPLE = {6, 7}                                           # may take a triple bond (with each other, not in a ring)
HALO = {9, 17, 35, 53}
CHALC = {8, 16, 34, 52}
RING_EL = {6, 7, 8, 16, 34}                               # atoms of rings that can count as aromatic
HMAX = {5: 4, 6: 4, 7: 4, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 32: 4, 33: 3, 34: 2, 35: 1, 51: 3, 52: 2, 53: 1}
VE = {5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 14: 4, 15: 5, 16: 6, 17: 7, 32: 4, 33: 5, 34: 6, 35: 7, 51: 5, 52: 6, 53: 7}


def usual_states(z, env, add=ADD):
    """States (charge, valence, cap, ring) of a heavy non-metal atom: cap = most extra bond order over its bonds (None:
    any); ring = None, "5" or "56": the state needs an aromatic ring of that size through the atom. env (atom_env): deg,
    mb (bonded to a metal), nto (O neighbours with no other heavy neighbour), elig (sizes of aromatic-eligible rings
    through the atom), pat (whole-ion patterns). The additions (ADD) are small inorganic or pseudohalide ions and the
    CO ligand, each recognised by its whole local pattern."""
    deg, mb, nto, pat = env["deg"], env["mb"], env["nto"], env["pat"]
    S = []
    if z == 6:
        S.append((0, 4, None, None))
        if ("cyanide" in add and "cyanide_C" in pat) or ("carbonyl" in add and "carbonyl_C" in pat) or \
                ("acetylide" in add and "acetylide_C" in pat):
            S.append((-1, 3, None, None))                          # [C-]#N, [C-]#[O+], [C-]#[C-]
    elif z == 7:
        S.append((0, 3, None, None))
        S.append((1, 4, 0, None))                                  # ammonium (single bonds only)
        if env["rings"] & {5, 6}:
            S.append((1, 4, 1, None))                              # pyridinium / imidazolium (aromatic: checked)
        if nto >= 2:
            S.append((1, 4, 1, None))                              # nitro, nitrate
        if "azide" in add and "azide_center" in pat:
            S.append((1, 4, None, None))                           # [N-]=[N+]=[N-]
        if 5 in env["rings"]:
            S.append((-1, 2, None, None))                          # azolate (aromatic: checked)
        if ("azide" in add and "azide_term" in pat) or ("dicyanamide" in add and "dca_center" in pat):
            S.append((-1, 2, None, None))                          # azide end, N#C[N-]C#N
    elif z in CHALC:
        S += [(0, 2, None, None), (-1, 1, None, None)]
        if z != 8 and env["en_nb"]:
            S.append((0, 4, None, None))                           # hypervalent S, Se, Te (bonded to O, N, halogen)
            if deg >= 4:
                S.append((0, 6, None, None))
        if deg == 0 and mb:
            S.append((-2, 0, None, None))                          # oxide, sulfide, selenide
        if z == 8 and "carbonyl" in add and "carbonyl_O" in pat:
            S.append((1, 3, None, None))
    elif z in (15, 33):
        S += [(0, 3, None, None), (0, 5, None, None)]
        if "hexafluoro" in add and "EF6" in pat:
            S.append((-1, 6, None, None))                          # PF6-, AsF6-
    elif z == 51:
        if "hexafluoro" in add and "EF6" in pat:
            S.append((-1, 6, None, None))                          # SbF6-
    elif z == 5:
        S += [(0, 3, None, None), (-1, 4, None, None)]             # borate
    elif z in (14, 32):
        S.append((0, 4, None, None))
        if "hexafluoro" in add and "EF6" in pat:
            S.append((-2, 6, None, None))                          # SiF6 2-, GeF6 2-
    elif z in HALO:
        S += [(0, 1, None, None), (-1, 0, None, None)]             # halide (no bond)
        if z != 9 and "perhalate" in add and "XOn" in pat:
            S += [(0, 3, None, None), (0, 5, None, None), (0, 7, None, None)]   # ClO4- ...
    return S


def broad_states(z):
    """Diagnostic: every charge -2..+2 with its octet valence (and expanded octets for heavier atoms)."""
    if z not in VE:
        return []
    S = []
    for q in (-2, -1, 0, 1, 2):
        e = VE[z] - q
        if e <= 0 or e > 8:
            continue
        v = e if e <= 4 else 8 - e
        vs = {v}
        if z not in (5, 6, 7, 8, 9):
            vs |= {x for x in (v + 2, v + 4, v + 6) if x <= e}
        S += [(q, x, None, None) for x in sorted(vs)]
    return S


def ox_states(el, kind="common"):
    from pymatgen.core import Element
    e = Element(el)
    ox = set(s for s in e.common_oxidation_states if s > 0) | set(OX_EXTRA.get(el, ()))
    if kind == "icsd":
        ox |= set(s for s in (e.icsd_oxidation_states or ()) if s > 0)
    return sorted(ox or {s for s in e.oxidation_states if s > 0})


def prepare(Z, frac, L):
    """Bond graph (loopmof.bonds), hydrogens on their nearest bonded heavy non-metal atom, non-metal components."""
    from loopmof.bonds import METALS, bond_graph

    Z = np.asarray(Z, int)
    frac = np.mod(np.asarray(frac, float), 1.0)
    L = np.asarray(L, float)
    N = len(Z)
    met = np.asarray(METALS)[Z]
    heavy = (Z > 1) & ~met
    g = bond_graph(L, frac, Z)
    E = list(zip(g["i"].tolist(), g["j"].tolist(), map(tuple, g["n"].tolist()), g["d"].tolist()))
    mb = np.zeros(N, bool)
    best, hh = {}, []
    for i, j, n, d in E:
        if met[j] and not met[i]:
            mb[i] = True
        if Z[i] == 1:
            if heavy[j] and (i not in best or d < best[i][2]):
                best[i] = (j, n, d)
            elif Z[j] == 1:
                hh.append((i, j, n))
    adj = [[] for _ in range(N)]
    for i, j, n, d in E:
        if heavy[i] and heavy[j]:
            adj[i].append((j, n))
    for h, (p, n, _) in best.items():
        adj[h].append((p, n))
        adj[p].append((h, tuple(-x for x in n)))
    for i, j, n in hh:
        if i not in best and j not in best:
            adj[i].append((j, n))
    _, _, comps = components(~met, adj)
    out = []
    for c in comps:
        at = c["atoms"]
        hv = [a for a in at if heavy[a]]
        hs = [a for a in at if Z[a] == 1]
        out.append({"atoms": at, "hv": hv, "hs": hs, "rank": c["rank"], "bound": bool(any(mb[a] for a in at)),
                    "carbon": bool(any(Z[a] == 6 for a in hv))})
    h0 = Counter(p for p, _, _ in best.values())
    deg = np.array([sum(1 for b, _ in adj[a] if heavy[b]) for a in range(N)])
    metals = Counter(int(Z[a]) for a in np.nonzero(met)[0])
    return {"Z": Z, "frac": frac, "L": L, "met": met, "heavy": heavy, "mb": mb, "adj": adj, "comps": out, "h0": h0,
            "deg": deg, "metals": metals}


def ring_info(Z, hv, adj, heavy):
    """SSSR rings of a finite component's heavy skeleton: list of (atoms, bonds) in global atom ids."""
    from rdkit import Chem
    idx = {a: k for k, a in enumerate(hv)}
    rw = Chem.RWMol()
    for a in hv:
        at = Chem.Atom(int(Z[a]))
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    for a in hv:
        for b, _ in adj[a]:
            if heavy[b] and a < b and b in idx and rw.GetBondBetweenAtoms(idx[a], idx[b]) is None:
                rw.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    out = []
    for ring in Chem.GetSymmSSSR(m):
        at = [hv[k] for k in ring]
        s = set(at)
        bonds = sorted({(min(a, b), max(a, b)) for a in at for b, _ in adj[a] if b in s and heavy[b] and a != b})
        out.append((at, bonds))
    return out


def eligible(Z, ring):
    at, _ = ring
    return len(at) in (5, 6) and all(int(Z[a]) in RING_EL for a in at) and \
        (len(at) == 6 or any(int(Z[a]) != 6 for a in at))


def atom_env(P, a, elig_sizes, ring_sizes=()):
    """Per-atom environment for usual_states, with the whole-ion patterns (H counts as given)."""
    Z, adj, heavy, deg, h0, mb = P["Z"], P["adj"], P["heavy"], P["deg"], P["h0"], P["mb"]
    nb = [b for b, _ in adj[a] if heavy[b]]
    z = int(Z[a])
    pat = set()

    def bare(b, d=None):                       # no hydrogen, and heavy degree d if given
        return h0[b] == 0 and (d is None or deg[b] == d)
    if z == 7 and deg[a] == 2 and bare(a) and all(Z[b] == 7 for b in nb) and any(bare(b, 1) for b in nb):
        pat.add("azide_center")
    if z == 7 and deg[a] == 1 and bare(a):
        c = nb[0]
        if Z[c] == 7 and deg[c] == 2 and bare(c) and all(Z[b] == 7 for b, _ in adj[c] if heavy[b]):
            pat.add("azide_term")
    if z == 6 and deg[a] == 1 and bare(a) and Z[nb[0]] == 7 and bare(nb[0], 1):
        pat.add("cyanide_C")
    if z == 7 and deg[a] == 2 and bare(a) and all(Z[b] == 6 and bare(b, 2) for b in nb):
        if all(any(Z[t] == 7 and bare(t, 1) for t, _ in adj[b] if heavy[t] and t != a) for b in nb):
            pat.add("dca_center")
    if z == 6 and deg[a] == 1 and bare(a) and Z[nb[0]] == 8 and bare(nb[0], 1):
        pat.add("carbonyl_C")
    if z == 8 and deg[a] == 1 and bare(a) and Z[nb[0]] == 6 and bare(nb[0], 1):
        pat.add("carbonyl_O")
    if z == 6 and deg[a] == 1 and bare(a) and Z[nb[0]] == 6 and bare(nb[0], 1):
        pat.add("acetylide_C")
    if z in (14, 15, 32, 33, 51) and deg[a] == 6 and all(Z[b] == 9 for b in nb):
        pat.add("EF6")
    if z in (17, 35, 53) and deg[a] >= 2 and all(Z[b] == 8 for b in nb):
        pat.add("XOn")
    return {"deg": int(deg[a]), "mb": bool(mb[a]), "pat": pat, "elig": set(elig_sizes), "rings": set(ring_sizes),
            "en_nb": any(int(Z[b]) in (7, 8, 9, 17, 35, 53) for b in nb),
            "nto": sum(1 for b in nb if Z[b] == 8 and deg[b] == 1)}


def unstable_graph(P, c):
    """Graph exclusions of a component: an organic peroxide (an O-O bond with either O bonded to C), an O bonded to two
    O (O3 chain), a gem-diolate (a carbon with four neighbours, heavy + H, carrying two or more terminal O without H,
    which can only be O-) and a CH2 with one heavy neighbour on a ring atom, which can only be =CH2.
    -> the group's name or None."""
    Z, adj, heavy, deg, h0 = P["Z"], P["adj"], P["heavy"], P["deg"], P["h0"]
    ring_atoms = {a for at, _ in ring_info(Z, c["hv"], adj, heavy) for a in at}

    def nbs(a):
        return {b for b, _ in adj[a] if heavy[b]}
    for a in c["hv"]:
        za, nb = int(Z[a]), nbs(a)
        if za == 8:
            oo = [b for b in nb if Z[b] == 8]
            if len(oo) >= 2:
                return "O3 chain"
            if oo and any(Z[t] == 6 for x in (a, oo[0]) for t in nbs(x)):
                return "organic peroxide"
        elif za == 6 and deg[a] + h0[a] == 4 and \
                sum(1 for b in nb if Z[b] == 8 and deg[b] == 1 and h0[b] == 0) >= 2:
            return "gem-diolate"
        elif za == 6 and deg[a] == 1 and h0[a] == 2 and any(b in ring_atoms for b in nb):
            return "ring methylene"
    return None


class MILP:
    def __init__(self):
        self.c, self.lb, self.ub, self.it = [], [], [], []
        self.rows, self.rlo, self.rhi = [], [], []

    def var(self, lb, ub, cost=0.0, integer=True):
        self.c.append(cost)
        self.lb.append(lb)
        self.ub.append(ub)
        self.it.append(1 if integer else 0)
        return len(self.c) - 1

    def con(self, coef, lo, hi):
        self.rows.append(coef)
        self.rlo.append(lo)
        self.rhi.append(hi)

    def solve(self, tlim=TLIM):
        """-> (status, x): status "ok", "infeasible" or "timeout"."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix
        if not self.c:
            return "ok", np.zeros(0)
        ri, ci, dv = [], [], []
        for r, coef in enumerate(self.rows):
            for k, v in coef.items():
                ri.append(r)
                ci.append(k)
                dv.append(v)
        cons = []
        if self.rows:
            A = csr_matrix((dv, (ri, ci)), shape=(len(self.rows), len(self.c)))
            cons = [LinearConstraint(A, np.asarray(self.rlo, float), np.asarray(self.rhi, float))]
        res = milp(c=np.asarray(self.c, float), integrality=np.asarray(self.it),
                   bounds=Bounds(np.asarray(self.lb, float), np.asarray(self.ub, float)), constraints=cons,
                   options={"time_limit": tlim})
        if res.x is None:
            return ("timeout" if res.status == 1 else "infeasible"), None
        return "ok", np.round(res.x).astype(int)


class Model:
    """Lewis-structure integer program over a set of finite components. Objective: - w_arom per aromatic ring + w_absq
    per unit of |component charge| + w_fc per unit of formal charge + w_hv per hypervalent atom + w_broad per state outside
    the usual set (broad mode); move_h lets hydrogens move (cost 1 per unit change, 2 per unit moved between components).
    excl applies the bond exclusions (no nitronate, no S=C, Se=C or Te=C at a hypervalent atom; no cumulated double
    bonds at a carbon bonded to carbon and no sulfenate, both skipped when hydrogens move); the graph exclusions are
    unstable_graph's, tested in natural()."""

    def __init__(self, P, comps, add=ADD, broad=False, move_h=False, w_arom=0.0, w_absq=0.0, w_fc=0.1, w_hv=0.05,
                 w_broad=1e5, w_q=0.0, fix_q=None, w_ringq=1.0, excl=True):
        self.P, self.comps, self.m = P, comps, MILP()
        self.S, self.B, self.W, self.Q, self.H = {}, {}, {}, [], {}
        self.bad = None
        Z, adj, heavy, deg, h0 = P["Z"], P["adj"], P["heavy"], P["deg"], P["h0"]
        m = self.m
        for c in comps:
            hv = c["hv"]
            hset = set(hv)
            rings = ring_info(Z, hv, adj, heavy)
            elig = [r for r in rings if eligible(Z, r)]
            ring_bonds = {b for _, bs in rings if len(_) <= 8 for b in bs}
            sizes = {a: [len(r[0]) for r in elig if a in r[0]] for a in hv}
            rsz = {a: [len(r[0]) for r in rings if a in r[0]] for a in hv}
            for a in hv:
                us = usual_states(int(Z[a]), atom_env(P, a, sizes[a], rsz[a]), add)
                v0 = us[0][1] if us else 0
                ringN = int(Z[a]) == 7 and bool(rsz[a])          # a ring N- / N+ must end up aromatic: avoid it
                st = [(q, v, cap, req, w_fc * abs(q) + (w_hv if (q == 0 and v > v0) else 0.0)
                       + (w_ringq if (ringN and q != 0 and cap != 0) else 0.0), False) for q, v, cap, req in us]
                if broad:
                    have = {(q, v) for q, v, cap, req, _, _ in st if cap is None and req is None}
                    st += [(q, v, None, None, w_broad, True) for q, v, _, _ in broad_states(int(Z[a])) if (q, v) not in have]
                if not st:
                    from pymatgen.core import Element
                    self.bad = f"element outside the table ({Element.from_Z(int(Z[a])).symbol})"
                    return
                self.S[a] = [(m.var(0, 1, cost), q, v, cap, req, br) for q, v, cap, req, cost, br in st]
                m.con({k: 1.0 for k, *_ in self.S[a]}, 1, 1)
            for a in hv:
                for b, _ in adj[a]:
                    if heavy[b] and a < b and b in hset and (a, b) not in self.B:
                        za, zb = int(Z[a]), int(Z[b])
                        emax = 2 if (za in TRIPLE and zb in TRIPLE) else (1 if (za in MULT and zb in MULT) else 0)
                        pa, pb = atom_env(P, a, ())["pat"], atom_env(P, b, ())["pat"]
                        if "carbonyl" in add and ("carbonyl_C" in pa | pb) and {za, zb} == {6, 8}:
                            emax = 2                                # C#O of a CO ligand
                        if "perhalate" in add and ("XOn" in pa | pb) and 8 in (za, zb):
                            emax = 1                                # X=O of a perhalate
                        if (a, b) in ring_bonds:
                            emax = min(emax, 1)                     # no triple bond in a ring
                        for u, w in ((a, b), (b, a)):               # a C with two terminal O: no C=C / C=N
                            if int(Z[u]) == 6 and int(Z[w]) in (6, 7) and \
                                    sum(1 for t, _ in adj[u] if heavy[t] and Z[t] == 8 and deg[t] == 1) >= 2:
                                emax = 0                            # (no 1,1-enediolate or enediol)
                            if excl and int(Z[u]) == 7 and int(Z[w]) == 6 and \
                                    sum(1 for t, _ in adj[u] if heavy[t] and Z[t] == 8 and deg[t] == 1) >= 2:
                                emax = 0                            # an N with two terminal O: no C=N (nitronate)
                        self.B[(a, b)] = (m.var(0, emax), emax)
            inc = {}
            for (a, b), (k, emax) in self.B.items():
                if a in hset:
                    inc.setdefault(a, []).append(((a, b), k, emax))
                    inc.setdefault(b, []).append(((a, b), k, emax))
            if excl:                                        # no S=C, Se=C, Te=C at a hypervalent atom
                for a in hv:
                    if int(Z[a]) in (16, 34, 52):
                        hvk = [k for k, q, v, cap, req, br in self.S[a] if q == 0 and v in (4, 6)]
                        for ab, kb, emax in (inc.get(a, []) if hvk else []):
                            o = ab[0] if ab[1] == a else ab[1]
                            if int(Z[o]) == 6 and emax:
                                m.con({kb: 1.0, **{k: 1.0 for k in hvk}}, -np.inf, 1.0)
            if excl and not move_h:
                for a in hv:
                    za, bl = int(Z[a]), inc.get(a, [])
                    other = [ab[0] if ab[1] == a else ab[1] for ab, _, _ in bl]
                    if za == 6 and deg[a] == 2 and h0[a] == 0 and len(bl) == 2 and any(int(Z[o]) == 6 for o in other):
                        t = m.var(0, 1)                     # no C=C=X: a triple and a single bond, not two doubles
                        m.con({bl[0][1]: 1.0, t: -2.0}, 0.0, 0.0)
                    if za == 16 and deg[a] + h0[a] == 2:
                        for (ab, k, _), o in zip(bl, other):
                            if int(Z[o]) == 8 and deg[o] == 1:
                                m.con({k: 1.0}, 1.0, np.inf)    # no sulfenate R-S-O(-/H): S=O to a terminal O
            # aromatic rings
            wr = []
            for at, bs in elig:
                w = m.var(0, 1, -w_arom)
                wr.append((w, at, bs))
                bset = set(bs)
                for a in at:
                    rin = [k for ab, k, _ in inc.get(a, []) if ab in bset]
                    m.con({**{k: 1.0 for k in rin}, w: 2.0}, -np.inf, 3.0)          # at most one ring double bond
                    if len(at) == 6 or int(Z[a]) == 6:
                        m.con({**{k: 1.0 for k in rin}, w: -1.0}, 0.0, np.inf)      # one ring double bond
                    for ab, k, emax in inc.get(a, []):
                        if ab not in bset and emax:
                            m.con({k: 1.0, w: float(emax)}, -np.inf, float(emax))   # no exocyclic double bond
                if len(at) == 5:
                    m.con({**{self.B[b][0]: 1.0 for b in bs}, w: -2.0}, 0.0, np.inf)
            self.W[id(c)] = wr
            # states: caps, aromatic-ring requirements, valence
            for a in hv:
                M = sum(emax for _, _, emax in inc.get(a, []))
                for k, q, v, cap, req, br in self.S[a]:
                    if cap is not None and M > cap:
                        m.con({**{kb: 1.0 for _, kb, _ in inc.get(a, [])}, k: float(M - cap)}, -np.inf, float(M))
                    if req is not None:
                        ok = [w for w, at, _ in wr if a in at and (len(at) == 5 or req == "56")]
                        m.con({k: 1.0, **{w: -1.0 for w in ok}}, -np.inf, 0.0)
            if move_h:
                for a in hv:
                    self.H[a] = m.var(0, HMAX.get(int(Z[a]), 0))
                    u = m.var(0, np.inf, 1.0, integer=False)
                    m.con({u: 1.0, self.H[a]: -1.0}, -h0[a], np.inf)
                    m.con({u: 1.0, self.H[a]: 1.0}, h0[a], np.inf)
                t = m.var(0, np.inf, 2.0, integer=False)
                tot0 = sum(h0[a] for a in hv)
                m.con({**{self.H[a]: 1.0 for a in hv}, t: -1.0}, -np.inf, tot0)
                m.con({**{self.H[a]: 1.0 for a in hv}, t: 1.0}, tot0, np.inf)
            for a in hv:
                coef = {k: 1.0 for _, k, _ in inc.get(a, [])}
                for k, q, v, cap, req, br in self.S[a]:
                    coef[k] = coef.get(k, 0.0) - v
                if move_h:
                    coef[self.H[a]] = 1.0
                    m.con(coef, -float(deg[a]), -float(deg[a]))
                else:
                    m.con(coef, -float(deg[a] + h0[a]), -float(deg[a] + h0[a]))
            qe = {k: float(q) for a in hv for k, q, *_ in self.S[a] if q}
            self.Q.append(qe)
            if w_q:
                for k, v in qe.items():
                    m.c[k] += w_q * v
            if fix_q is not None:
                if qe:
                    m.con(dict(qe), float(fix_q), float(fix_q))
                elif fix_q != 0:
                    self.bad = "infeasible"
            if w_absq:
                p = m.var(0, np.inf, w_absq, integer=False)
                m.con({**qe, p: -1.0}, -np.inf, 0.0)
                m.con({**{k: -v for k, v in qe.items()}, p: -1.0}, -np.inf, 0.0)
        if move_h:
            tot = sum(h0[a] for c in comps for a in c["hv"])
            m.con({self.H[a]: 1.0 for c in comps for a in c["hv"]}, tot, tot)
        self.Y = {}

    def balance(self, fixed_q=0, ox="common", fix=None):
        """Charges balance the metals (one oxidation state per element); fix = per-component charge, if given."""
        from pymatgen.core import Element
        m, P = self.m, self.P
        coef = {}
        rhs = -float(fixed_q)
        for i, qe in enumerate(self.Q):
            if fix is not None and fix[i] is not None:
                rhs -= fix[i]
            else:
                for k, v in qe.items():
                    coef[k] = coef.get(k, 0.0) + v
        for el, n in P["metals"].items():
            ys = [(m.var(0, 1), s) for s in ox_states(Element.from_Z(el).symbol, ox)]
            self.Y[Element.from_Z(el).symbol] = ys
            m.con({k: 1.0 for k, _ in ys}, 1, 1)
            for k, s in ys:
                coef[k] = float(n * s)
        if coef:
            m.con(coef, rhs, rhs)
        elif rhs != 0:
            self.bad = "no balance"

    def solve(self):
        if self.bad:
            return {"ok": False, "reason": self.bad}
        st, x = self.m.solve()
        if st != "ok":
            return {"ok": False, "reason": st}
        P, Z = self.P, self.P["Z"]
        states, unusual = {}, []
        for a, ss in self.S.items():
            k, q, v, cap, req, br = next(s for s in ss if x[s[0]] == 1)
            states[a] = (q, v)
            if br:
                from pymatgen.core import Element
                unusual.append((a, Element.from_Z(int(Z[a])).symbol, q, v, int(P["deg"][a]), int(P["h0"][a]),
                                bool(P["mb"][a])))
        out = {"ok": True, "states": states, "bonds": {ab: 1 + int(x[k]) for ab, (k, _) in self.B.items()},
               "h": {a: (int(x[self.H[a]]) if self.H else int(P["h0"][a])) for a in self.S},
               "q": [int(round(sum(v * x[k] for k, v in qe.items()))) for qe in self.Q],
               "arom": [int(sum(x[w] for w, _, _ in self.W[id(c)])) for c in self.comps],
               "ox": {el: next(s for k, s in ys if x[k] == 1) for el, ys in self.Y.items()}, "unusual": unusual}
        if self.H:
            out["changes"] = int(sum(abs(out["h"][a] - P["h0"][a]) for a in self.S))
        return out


def molecule(P, c, sol, sa=True):
    """RDKit molecule of one component from a solution: SMILES, charge, linker flag, aromatic atoms (RDKit's model),
    ring_ok (every ring N- and every ring N+ with a multiple bond aromatic), SA (sascorer, neutralised)."""
    from rdkit import Chem
    Z = P["Z"]
    hv = c["hv"]
    idx = {a: k for k, a in enumerate(hv)}
    rw = Chem.RWMol()
    for a in hv:
        q, v = sol["states"][a]
        at = Chem.Atom(int(Z[a]))
        at.SetFormalCharge(int(q))
        at.SetNoImplicit(True)
        at.SetNumExplicitHs(int(sol["h"][a]))
        rw.AddAtom(at)
    multi = set()
    for (a, b), o in sol["bonds"].items():
        if a in idx and b in idx:
            rw.AddBond(idx[a], idx[b], {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[o])
            if o > 1:
                multi |= {a, b}
    mol = rw.GetMol()
    rec = {"charge": int(sum(sol["states"][a][0] for a in hv)), "n_heavy": len(hv),
           "linker": bool(c["carbon"] and c["bound"]), "smiles": None, "sa": None, "sanitized": False,
           "n_arom": 0, "ring_ok": True}
    try:
        Chem.SanitizeMol(mol)
        rec["sanitized"] = True
        rec["smiles"] = Chem.MolToSmiles(mol)
        rec["n_arom"] = int(sum(at.GetIsAromatic() for at in mol.GetAtoms()))
        for a in hv:
            at = mol.GetAtomWithIdx(idx[a])
            q = sol["states"][a][0]
            if int(Z[a]) == 7 and at.IsInRing() and not at.GetIsAromatic() and (q == -1 or (q == 1 and a in multi)):
                rec["ring_ok"] = False
        if c["carbon"] and sa:
            rec["sa"] = sa_score(mol)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:160]
    return rec


def comp_key(P, c):
    """Canonical key of a component: its single-bond skeleton with hydrogen counts (RDKit canonical SMILES), whether it
    is bound to a metal, and for a single atom whether that atom is (it decides the oxide state)."""
    from rdkit import Chem
    Z, adj, heavy, h0, mb = P["Z"], P["adj"], P["heavy"], P["h0"], P["mb"]
    hv = c["hv"]
    idx = {a: k for k, a in enumerate(hv)}
    rw = Chem.RWMol()
    for a in hv:
        at = Chem.Atom(int(Z[a]))
        at.SetNoImplicit(True)
        at.SetNumExplicitHs(int(h0[a]))
        at.SetIsotope(1 + int(h0[a]) + (10 if (len(hv) == 1 and mb[a]) else 0))   # H count (and oxide flag) in the key
        rw.AddAtom(at)
    for a in hv:
        for b, _ in adj[a]:
            if heavy[b] and a < b and b in idx and rw.GetBondBetweenAtoms(idx[a], idx[b]) is None:
                rw.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(m), bool(c["bound"])


def natural(P, c, qrange=(-12, 6)):
    """Feasible charges of a component (same parity, within qrange), its Lewis structure at each (most Kekule-aromatic,
    fewest formal charges), RDKit's aromatic atom count at each; natural charges = most aromatic (ties: least |q|) and
    least |q| (ties: most aromatic). -> (result, None) or (None, reason); reason "unstable group (...)" when only
    the exclusions stand in the way."""
    ug = unstable_graph(P, c)
    if ug:
        return None, f"unstable group ({ug})"
    res, why = _natural(P, c, qrange)
    if res is None and why == "infeasible" and \
            Model(P, [c], w_q=1.0, w_fc=0.0, w_hv=0.0, w_ringq=0.0, excl=False).solve()["ok"]:
        why = "unstable group (bond rule)"
    return res, why


def _natural(P, c, qrange):
    lo = Model(P, [c], w_q=1.0, w_fc=0.0, w_hv=0.0, w_ringq=0.0).solve()      # the charge objective alone
    if not lo["ok"]:
        return None, lo["reason"]
    hi = Model(P, [c], w_q=-1.0, w_fc=0.0, w_hv=0.0, w_ringq=0.0).solve()
    qlo, qhi = lo["q"][0], (hi["q"][0] if hi["ok"] else lo["q"][0])
    qs = [q for q in range(qlo, qhi + 1, 2) if qrange[0] <= q <= qrange[1]] or [qlo]
    reps, nsan, ring_bad = {}, 0, 0
    for q in qs:
        r = Model(P, [c], w_arom=10.0, fix_q=q).solve()
        if not r["ok"]:
            continue
        if not c["carbon"]:                      # inorganic ion: no aromaticity, no SA, no RDKit step needed
            reps[q] = (r, 0)
            continue
        rec = molecule(P, c, r, sa=False)
        if not rec["sanitized"]:
            nsan += 1
            continue
        if not rec["ring_ok"]:
            ring_bad += 1
            continue
        reps[q] = (r, rec["n_arom"])
    if not reps:
        return None, ("sanitisation failure" if nsan else "ring N charge outside an aromatic ring" if ring_bad else "infeasible")
    qa = max(reps, key=lambda q: (reps[q][1], -abs(q), -q))
    qm = min(reps, key=lambda q: (abs(q), -reps[q][1], q))
    return {"arom": (qa, reps[qa][0]), "minq": (qm, reps[qm][0]), "A": {q: reps[q][1] for q in reps}, "nsan": nsan}, None


def hydrogen_only(P):
    """Fixed charge of the hydrogen-only fragments, or None if one is not a hydride or H2."""
    q = 0
    for c in P["comps"]:
        if c["rank"] == 0 and not c["hv"]:
            hs = c["hs"]
            if len(hs) == 1 and P["mb"][hs[0]]:
                q -= 1
            elif not (len(hs) == 2 and any(b == hs[1] for b, _ in P["adj"][hs[0]])):
                return None
    return q


def check(item):
    """Chemistry record of one structure item = (key, name, Z, frac, lattice, extra fields copied to the record)."""
    key, name, Z, frac, L, extra = item
    t0 = time.time()
    out = {"key": key, "name": name, "N": len(Z), **extra, "lewis": False, "chem_ok": False}
    try:
        P = prepare(Z, frac, L)
        if any(c["rank"] > 0 for c in P["comps"]):
            out["status"] = "polymeric non-metal component"
            return out
        fq = hydrogen_only(P)
        if fq is None:
            out["status"] = "hydrogen-only fragment"
            return out
        comps = [c for c in P["comps"] if c["hv"]]
        cache, nat, bad, keys, nsan = {}, [], [], [], 0
        for c in comps:
            k = comp_key(P, c)
            if k not in cache:
                res, why = natural(P, c)
                cache[k] = (res, why, c)
                nsan += (res or {}).get("nsan", 0) + (why == "sanitisation failure")
            res, why, c0 = cache[k]
            keys.append(k)
            if res is None:
                bad.append((c, why))
                nat.append(None)
            else:
                nat.append((res["arom"][0], res["minq"][0]))
        out["sanitize_skip"] = int(nsan)          # candidate charge states of carbon components RDKit could not build
        out["nat_detail"] = [(k[0][:120], sorted(v[0]["A"].items()), v[0]["arom"][0], v[0]["minq"][0])
                             for k, v in cache.items() if v[0] is not None][:12]
        if bad:
            reasons = Counter(r for _, r in bad)
            el = [r for r in reasons if r.startswith("element outside")]
            unst = all(r.startswith("unstable group") for r in reasons)
            out["status"] = el[0] if el else ("timeout" if "timeout" in reasons else
                                              "unstable group" if unst else "no closed-shell Lewis structure")
            d = {"n_bad": len(bad), "reasons": dict(reasons)}
            seen, done = set(), set()
            un, smi = Counter(), []
            for c, r in bad:
                k = comp_key(P, c)
                if r == "timeout" or r.startswith("element outside") or r.startswith("unstable group") or \
                        k in done or len(done) >= 8:
                    continue
                done.add(k)
                b = Model(P, [c], broad=True, w_arom=1.0).solve()
                if b["ok"]:
                    un.update({u[1:] for u in b["unusual"]})
                    s_ = molecule(P, c, b, sa=False)
                    if s_["smiles"] not in seen:
                        seen.add(s_["smiles"])
                        smi.append((s_["smiles"], s_["charge"]))
            d["unusual"] = sorted(un.items())
            d["unusual_smiles"] = smi[:4]
            out["diag"] = d
            return out
        # the balance over the natural charges
        m = MILP()
        from pymatgen.core import Element
        X, rhs = {}, -float(fq) - sum(qa for qa, _ in nat)
        coef, XK = {}, {}
        for i, (qa, qm) in enumerate(nat):                       # identical components share one charge
            if qm != qa:
                if keys[i] not in XK:
                    XK[keys[i]] = m.var(0, 1, 1.0)
                X[i] = XK[keys[i]]
                coef[X[i]] = coef.get(X[i], 0.0) + float(qm - qa)
        Y = {}
        for el, n in P["metals"].items():
            sym = Element.from_Z(el).symbol
            Y[sym] = [(m.var(0, 1), s) for s in ox_states(sym)]
            m.con({k: 1.0 for k, _ in Y[sym]}, 1, 1)
            for k, s in Y[sym]:
                coef[k] = float(n * s)
        if coef:
            m.con(coef, rhs, rhs)
        st, x = m.solve() if (coef or rhs == 0) else ("infeasible", None)
        out["natural_q"] = [list(p) for p in nat]
        if st != "ok":
            out["status"] = "timeout" if st == "timeout" else "charges do not balance"
            d = {}
            ic = Model(P, comps)
            # balance with ICSD states, natural charges: a small search over the same choices
            m2 = MILP()
            coef2, X2, XK2 = {}, {}, {}
            for i, (qa, qm) in enumerate(nat):
                if qm != qa:
                    if keys[i] not in XK2:
                        XK2[keys[i]] = m2.var(0, 1, 1.0)
                    X2[i] = XK2[keys[i]]
                    coef2[X2[i]] = coef2.get(X2[i], 0.0) + float(qm - qa)
            Y2 = {}
            for el, n in P["metals"].items():
                sym = Element.from_Z(el).symbol
                Y2[sym] = [(m2.var(0, 1), s) for s in ox_states(sym, "icsd")]
                m2.con({k: 1.0 for k, _ in Y2[sym]}, 1, 1)
                for k, s in Y2[sym]:
                    coef2[k] = float(n * s)
            if coef2:
                m2.con(coef2, rhs, rhs)
            st2, x2 = m2.solve()
            d["icsd"] = st2 == "ok"
            if st2 == "ok":
                d["icsd_ox"] = {sym: next(s for k, s in ys if x2[k] == 1) for sym, ys in Y2.items()}
            ic.balance(fixed_q=fq)
            r = ic.solve()
            d["anyq"] = bool(r["ok"])                                      # any feasible charge per component
            if r["ok"]:
                d["anyq_shift"] = [int(q - qa) for q, (qa, qm) in zip(r["q"], nat) if q not in (qa, qm)]
            mh = Model(P, comps, move_h=True)
            mh.balance(fixed_q=fq)
            r = mh.solve()
            d["moveh"] = bool(r["ok"])
            d["changes"] = r.get("changes")
            out["diag"] = d
            return out
        out["ox"] = {sym: next(s for k, s in ys if x[k] == 1) for sym, ys in Y.items()}
        recs, mols = {}, []
        for i, k in enumerate(keys):
            res, _, c0 = cache[k]
            pick = "minq" if (i in X and x[X[i]] == 1) else "arom"
            if (k, pick) not in recs:
                recs[(k, pick)] = molecule(P, c0, res[pick][1])
            mols.append(recs[(k, pick)])
        out["lewis"] = True
        out["components"] = mols
        out["sanitize_fail"] = int(sum(1 for (k, _), r in recs.items() if not r["sanitized"] and cache[k][2]["carbon"]))
        out["sa_max"] = max((r["sa"] for r in mols if r["linker"] and r["sa"] is not None), default=None)
        out["sa_none"] = int(sum(r["linker"] and r["sa"] is None for r in mols))
        out["chem_ok"] = bool(out["sanitize_fail"] == 0 and all(
            r["sa"] is None or r["sa"] <= SA_MAX for r in mols if r["linker"]))
        out["redox_choice"] = int(sum(1 for i in X if x[X[i]] == 1))   # components at their least-charged charge
        out["status"] = "lewis"
    except Exception as e:  # noqa: BLE001
        import traceback
        out["status"] = f"error {type(e).__name__}: {e}"[:200]
        out["trace"] = traceback.format_exc()[-800:]
    finally:
        out["t"] = round(time.time() - t0, 2)
    return out


def _worker(conn, fn):
    while True:
        msg = conn.recv()
        if msg is None:
            break
        i, item = msg
        conn.send((i, fn(item)))


def run_pool(items, nproc, timeout=1200.0, fn=None):
    """Process pool that kills a task after `timeout` s (each program has its own 120 s limit). fn (default: check)
    is applied to every item."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context("fork")
    out = [None] * len(items)
    todo = list(range(len(items)))[::-1]

    def start():
        a, b = ctx.Pipe()
        pr = ctx.Process(target=_worker, args=(b, fn or check), daemon=True)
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
    done = 0
    while any(w["i"] is not None for w in workers):
        ready = wait([w["c"] for w in workers if w["i"] is not None], timeout=1.0)
        for w in workers:
            if w["i"] is not None and w["c"] in ready:
                i, res = w["c"].recv()
                out[i] = res
                done += 1
                if done % 500 == 0:
                    print(f"  {done} / {len(items)}", flush=True)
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
