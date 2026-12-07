"""The bond rule: MOFChecker's tuned VESTA cutoffs.

Two atoms are bonded when |r_i - (r_j + n L)| <= cutoff(element_i, element_j) for some lattice translation n, with the
cutoffs of structuregraph_helpers 0.0.9 (data/tuned_vesta.yml) as MOFChecker uses them: a pair missing from the table
never bonds, and when the table lists both orders of a pair with different values the later entry holds for both.
The model's bond graphs and the graph-kept test of the evaluation both use this rule.
"""
import hashlib
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import yaml
from pymatgen.core.periodic_table import Element


def _vesta_path():
    spec = importlib.util.find_spec("structuregraph_helpers")
    if spec is None or spec.origin is None:
        raise FileNotFoundError("the bond rule needs structuregraph_helpers 0.0.9 (see requirements.txt)")
    return Path(spec.origin).parent / "data" / "tuned_vesta.yml"


SHA256 = "4e6af6384c3f90bcb9e038514c2d8fbfc8e30f26188b2b90a87580bf3b276dc5"


def _load_cutoffs():
    raw = _vesta_path().read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        warnings.warn("tuned_vesta.yml differs from the table of structuregraph_helpers 0.0.9 used in the paper")
    table = yaml.load(raw, Loader=yaml.UnsafeLoader)
    look = {}
    for (a, b), d in table.items():
        try:
            za, zb = Element(a).Z, Element(b).Z
        except ValueError:
            continue
        look[(za, zb)] = float(d)
        look[(zb, za)] = float(d)
    return look


CUTOFF = _load_cutoffs()
ZMAX = 104
CUT = np.zeros((ZMAX, ZMAX))
for (za, zb), d in CUTOFF.items():
    if za < ZMAX and zb < ZMAX:
        CUT[za, zb] = d

METALS = np.zeros(ZMAX, dtype=bool)
for z in range(1, ZMAX):
    el = Element.from_Z(z)
    METALS[z] = bool(el.is_metal or el.is_metalloid) and el.symbol not in ("B", "Si", "Ge", "As", "Sb", "Te")


def max_cutoff(Z):
    zs = np.unique(Z)
    return float(CUT[np.ix_(zs, zs)].max())


def neighbor_pairs(lattice, frac, Z, rmax, eps=1e-8):
    """All pairs (i, j, n) with |r_i - r_j - n L| <= rmax, in both directions: i, j, n (M, 3) and the distances."""
    from pymatgen.core import Lattice, Structure

    s = Structure(Lattice(lattice), [int(z) for z in Z], frac, coords_are_cartesian=False, to_unit_cell=False)
    ci, pj, off, dist = s.get_neighbor_list(r=rmax + 1e-6, numerical_tol=eps)
    return ci.astype(np.int64), pj.astype(np.int64), np.rint(off).astype(np.int64), dist


def bond_graph(lattice, frac, Z):
    """Directed edges of the periodic bond graph (both directions): dict of i, j, n, d and the cutoffs."""
    Z = np.asarray(Z)
    i, j, n, d = neighbor_pairs(lattice, frac, Z, max_cutoff(Z))
    cut = CUT[Z[i], Z[j]]
    keep = (cut > 0) & (d <= cut)
    return {"i": i[keep], "j": j[keep], "n": n[keep], "d": d[keep], "cut": cut[keep]}


def pairs_of(L, x, Z):
    """Bonded atom pairs i < j of a structure (periodic images collapsed) as an int32 (M, 2) array."""
    g = bond_graph(L, x, Z)
    p = {(min(a, b), max(a, b)) for a, b in zip(g["i"].tolist(), g["j"].tolist()) if a != b}
    return np.array(sorted(p), np.int32).reshape(-1, 2)
