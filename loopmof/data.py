"""QMOF training data: the structures and bond graphs of the paper's split, datasets and batching.

The data folder (environment variable LOOPMOF_DATA, default ../data/qmof-split next to the code folder) holds
  splits.json            {"train": [qmof ids], "val": [...], "test": [...]}, the paper's random 80/10/10 split
  qmof_structures.pkl    {qmof id: {"Z", "frac", "params"}}: elements, fractional coordinates and cell parameters of
                         every QMOF structure in canonical form (primitive cell, Niggli-reduced, atoms in a canonical
                         order); the models build the cell matrix from the parameters (loopmof.geometry.lattice_matrix)
  qmof_bonds.pkl         {qmof id: (M, 2) int32 array of bonded atom pairs i < j under the bond rule}
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from loopmof.geometry import lattice_matrix

CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("LOOPMOF_DATA", CODE.parent / "data" / "qmof-split"))
_CACHE = {}


def _load(name):
    if name not in _CACHE:
        p = DATA / name
        _CACHE[name] = json.load(open(p)) if p.suffix == ".json" else pickle.load(open(p, "rb"))
    return _CACHE[name]


def structures():
    return _load("qmof_structures.pkl")


def split_ids(split, nmax=500):
    """QMOF ids of a split ("train", "val" or "test") with at most nmax atoms, in the order of splits.json."""
    s = structures()
    return [q for q in _load("splits.json")[split] if s.get(q) is not None and len(s[q]["Z"]) <= nmax]


def load_split(split, nmax=500):
    """Records (Z, fractional coordinates, lattice) of a split, as the models are trained on them."""
    s = structures()
    return [
        (
            np.asarray(s[q]["Z"], np.int64),
            np.asarray(s[q]["frac"], np.float64),
            lattice_matrix(np.asarray(s[q]["params"], float)).astype(np.float32),
        )
        for q in split_ids(split, nmax)
    ]


def load_bonds(ids):
    b = _load("qmof_bonds.pkl")
    return [b[q] for q in ids]


class StructureDataset(torch.utils.data.Dataset):
    """Training structures with their bond graphs, followed by fine-tuning pairs.

    A structure item is (Z, x, L, bonds, extra) with its origin shifted at random (a new shift every epoch when
    augment is set). A fine-tuning pair is a dict with the target structure (Z, x, L, pairs), the source structure
    that is noised in its place (xs, its declared bonds dp) and optionally a noise band (band = (lo, hi) A)."""

    def __init__(self, recs, bonds, augment, seed=0, pairs=None):
        self.recs, self.bonds, self.augment, self.seed, self.epoch = recs, bonds, augment, seed, 0
        self.pairs = pairs or []

    def __len__(self):
        return len(self.recs) + len(self.pairs)

    def _shift(self, i):
        return np.random.default_rng([self.seed, self.epoch, i] if self.augment else [12345, i]).random(3)

    def __getitem__(self, i):
        sh = self._shift(i)
        if i < len(self.recs):
            Z, x, L = self.recs[i]
            return Z, np.mod(x + sh, 1.0), L, self.bonds[i], {}
        s = self.pairs[i - len(self.recs)]
        ex = {"xs": np.mod(s["xs"] + sh, 1.0), "dp": s["dp"]}
        if s.get("band") is not None:
            ex["band"] = s["band"]
        return s["Z"], np.mod(s["x"] + sh, 1.0), s["L"], s["pairs"], ex


def collate(batch):
    """Padded tensors: Z (B, N), x (B, N, 3), L (B, 3, 3), pad (B, N), E (B, N, N); for fine-tuning pairs also xs,
    Es (the source's declared bonds), has_s and band."""
    B, N = len(batch), max(len(b[0]) for b in batch)
    Z = np.zeros((B, N), np.int64)
    x = np.zeros((B, N, 3), np.float32)
    L = np.zeros((B, 3, 3), np.float32)
    pad = np.ones((B, N), bool)
    E = np.zeros((B, N, N), bool)
    for k, (z, xx, ll, p, _) in enumerate(batch):
        n = len(z)
        Z[k, :n], x[k, :n], L[k], pad[k, :n] = z, xx, ll, False
        E[k, p[:, 0], p[:, 1]] = True
        E[k, p[:, 1], p[:, 0]] = True
    out = {"Z": torch.from_numpy(Z), "x": torch.from_numpy(x), "L": torch.from_numpy(L), "pad": torch.from_numpy(pad),
           "E": torch.from_numpy(E)}
    if any("xs" in b[4] for b in batch):
        xs, Es, has = x.copy(), E.copy(), np.zeros(B, bool)
        for k, b in enumerate(batch):
            if "xs" in b[4]:
                xs[k, : len(b[0])], has[k] = b[4]["xs"], True
                Es[k] = False
                p = b[4]["dp"]
                Es[k, p[:, 0], p[:, 1]] = Es[k, p[:, 1], p[:, 0]] = True
        out.update(xs=torch.from_numpy(xs), Es=torch.from_numpy(Es), has_s=torch.from_numpy(has))
    if any(b[4].get("band") is not None for b in batch):
        bd = np.full((B, 2), -1.0, np.float32)
        for k, b in enumerate(batch):
            if b[4].get("band") is not None:
                bd[k] = b[4]["band"]
        out["band"] = torch.from_numpy(bd)
    return out


def cut_batches(order, lens, bs, budget=0):
    """Consecutive batches of at most bs structures; with a budget, also at most `budget` atom pairs per batch
    (batch size x (largest N)^2)."""
    if not budget:
        return [order[i : i + bs].tolist() for i in range(0, len(order), bs)]
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and j - i < bs and (j - i + 1) * int(lens[order[j]]) ** 2 <= budget:
            j += 1
        out.append(order[i:j].tolist())
        i = j
    return out


def cosine_lr(step, total, warmup, lr):
    """Linear warm-up followed by cosine decay to zero."""
    if step < warmup:
        return lr * step / max(warmup, 1)
    return lr * 0.5 * (1 + np.cos(np.pi * min(1.0, (step - warmup) / max(total - warmup, 1))))
