"""The distributions of Figure 5: the database's structures against the QMOF training structures.

    python analysis/distributions.py [--out figure5.csv]

Strict-valid and relaxed-valid structures of the database (data/loopmof-database/properties.csv) against the 16,297
training structures (data/experiments/analyses/qmof/structures.csv: atoms, density, LCD and PLD from QMOF's own table,
void fraction, dimensionality, metal nodes and metals from our analysis, topology from CrystalNets.jl).
  (a)-(e)  Gaussian kernel density estimates (% of structures per unit, bandwidth per quantity; values beyond the axis
           count but are not drawn) of atoms per cell, density, largest included and pore-limiting diameter (Zeo++ for
           the database) and void fraction
  (f)      share of the analysed structures by dimensionality
  (g)-(i)  share of the structures that contain each of the six commonest metals, metal nodes and topologies, the
           last among the structures whose single-node net has a name
--out writes the plotted values (panel, series, x, y; series database-strict-valid, database-relaxed-valid, training).
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
PROPS = DATA / "loopmof-database" / "properties.csv"
QMOF = DATA / "experiments" / "analyses" / "qmof" / "structures.csv"
KDE = {"atoms": ("n_atoms", "n_atoms", 0, 500, 8), "density": ("density_g_per_cm3", "density_g_per_cm3", 0, 3, 0.04),
       "lcd": ("zeopp_lcd_A", "lcd_A", 0, 12, 0.2), "pld": ("zeopp_pld_A", "pld_A", 0, 12, 0.2),
       "void": ("void_fraction", "void_fraction", 0, 1, 0.015)}
NODES = ("single metal", "rod (1D)", "dimer", "paddlewheel-like dimer", "inorganic layer (2D)", "M4(mu4-O)")


def kde(x, lo, hi, h, n=141):
    """Gaussian kernel density (% of structures per unit) on n points of [lo, hi], over a histogram of bin h / 8."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    step = h / 8
    edges = np.arange(x.min() - step, x.max() + 2 * step, step)
    c = np.histogram(x, edges)[0]
    mid, keep = 0.5 * (edges[:-1] + edges[1:]), c > 0
    g = np.linspace(lo, hi, n)
    return g, 100 * (np.exp(-0.5 * ((g[:, None] - mid[None, keep]) / h) ** 2) @ c[keep] / (len(x) * h * np.sqrt(2 * np.pi)))


def node_classes(s):
    """Node classes of a nodes entry ("class elements; class elements", elements as in Cu2 or CuDy2)."""
    return {x.strip().rsplit(" ", 1)[0] for x in str(s).split(";") if x.strip()}


def named(series):
    t = series.fillna("").astype(str)
    t = t[~t.isin(["", "UNKNOWN", "0-dimensional", "ERROR"])].str.split(",").str[0].str.strip()
    return t.value_counts(normalize=True) * 100, len(t)


def values():
    """The plotted values as a table (panel, series, x, y) and the sets they come from: the strict-valid (S) and
    relaxed-valid (V) structures of the database, the training structures (Q) and those of them analysed (T)."""
    D = pd.read_csv(PROPS, low_memory=False, usecols=["strict_valid", "relaxed_valid", "metals", "nodes", "dimensionality",
                                                      "crystalnets_topology"] + [v[0] for v in KDE.values()])
    S, V = D[D.strict_valid == 1], D[D.relaxed_valid == 1]
    Q = pd.read_csv(QMOF, low_memory=False)
    Q = Q[Q.split == "train"]
    T = Q[Q.chemistry_analysis == "ok"]
    sets = (("database-strict-valid", S), ("database-relaxed-valid", V))
    rows = []
    for panel, (cd, cq, lo, hi, h) in KDE.items():
        for name, X in sets + (("training", Q),):
            g, y = kde(X[cd if name != "training" else cq].dropna(), lo, hi, h)
            rows += [(panel, name, x_, y_) for x_, y_ in zip(g, y)]
    for name, X in sets:
        A = X[X.dimensionality.notna()]
        nc = Counter(c for s in A.nodes.fillna("") for c in node_classes(s))
        rows += [("nodes", name, k, 100 * nc[k] / len(A)) for k in NODES]
        dc = Counter(int(d) for d in A.dimensionality)
        rows += [("dimensionality", name, d, 100 * dc[d] / sum(dc.values())) for d in range(4)]
    nt = Counter(c for s in T.nodes.fillna("") for c in node_classes(s))
    rows += [("nodes", "training", k, 100 * nt[k] / len(T)) for k in NODES]
    dt = Counter(int(d) for d in T.dimensionality.dropna())
    rows += [("dimensionality", "training", d, 100 * dt[d] / sum(dt.values())) for d in range(4)]
    ms = Counter(m for s in S.metals.fillna("").astype(str) for m in s.split())
    mq = Counter(m for s in Q.metals.fillna("").astype(str) for m in s.split())
    top = [m for m, _ in Counter({m: ms[m] / len(S) + mq[m] / len(Q) for m in set(ms) | set(mq)}).most_common(6)]
    for name, X in sets + (("training", Q),):
        mc = Counter(m for s in X.metals.fillna("").astype(str) for m in s.split())
        rows += [("metals", name, m, 100 * mc[m] / len(X)) for m in top]
    ts, _ = named(S.crystalnets_topology)
    tq, _ = named(Q.crystalnets_topology)
    tops = list(ts.add(tq, fill_value=0).sort_values(ascending=False).index[:6])
    for name, X in sets + (("training", Q),):
        tx, _ = named(X.crystalnets_topology)
        rows += [("topologies", name, t, float(tx.get(t, 0))) for t in tops]
    return pd.DataFrame(rows, columns=["panel", "series", "x", "y"]), S, V, Q, T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R, S, V, Q, T = values()
    if a.out:
        R.to_csv(a.out, index=False)
    print(f"database: {len(S):,} strict-valid, {len(V):,} relaxed-valid; training {len(Q):,} ({len(T):,} analysed)")
    for panel, (cd, cq, *_) in KDE.items():
        print(f"  median {panel:8s} strict-valid {S[cd].median():8.2f}   training {Q[cq].median():8.2f}")
    for panel in ("dimensionality", "nodes", "metals", "topologies"):
        x = R[R.panel == panel].pivot(index="x", columns="series", values="y")
        x = x.loc[[i for i in R[R.panel == panel].x.drop_duplicates()]]
        print(f"  {panel} (% of structures)\n" + x.round(1).to_string())


if __name__ == "__main__":
    main()
