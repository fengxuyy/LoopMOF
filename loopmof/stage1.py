"""Stage 1 of LoopMOF: a small causal transformer that writes the composition and the cell as a sequence of tokens.

Sequence: BOS, (element, count) for each element in descending atomic number, SEP, the volume per atom V, the lengths
a, b, c and the angles alpha, beta, gamma, EOS. V takes NV bins log-uniform on [VMIN, VMAX] A^3 and is decoded
uniformly within its bin; the lengths take NLEN bins log-uniform on [LMIN, LMAX] A and are decoded uniformly within
their bin; the angles take bins of ANG_STEP degrees from AMIN to AMAX and are decoded at the bin centre. The decoded
cell is scaled isotropically to the volume N x V, so the lengths carry the shape and V the density.

Sampling is ancestral under grammar masks that define the output space (elements strictly descending, counts keeping
the total at most NMAX, one V token, six cell tokens, and gamma bins that would give a volume factor V / abc below
VOL_MIN masked). The sampled cell is Niggli reduced before stage 2.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from loopmof.data import split_ids, structures
from loopmof.geometry import lattice_matrix

PAD, BOS, SEP, EOS = 0, 1, 2, 3
ZMAX, NMAX = 100, 500
EL0 = 4
CNT0 = EL0 + ZMAX
NLEN, LMIN, LMAX = 256, 3.0, 60.0
LEN0 = CNT0 + NMAX
ANG_STEP, AMIN, AMAX = 0.25, 60.0, 120.0
NANG = int(round((AMAX - AMIN) / ANG_STEP)) + 1
ANG0 = LEN0 + NLEN
NV, VMIN, VMAX = 256, 4.0, 80.0
V0 = ANG0 + NANG
VOCAB = V0 + NV
MAXLEN = 41
VOL_MIN = 0.5


def len_bin(a):
    u = (np.log(a) - np.log(LMIN)) / (np.log(LMAX) - np.log(LMIN))
    return int(np.clip(np.floor(u * NLEN), 0, NLEN - 1))


def len_value(k, rng=None):
    u = (k + (rng.random() if rng is not None else 0.5)) / NLEN
    return float(np.exp(np.log(LMIN) + u * (np.log(LMAX) - np.log(LMIN))))


def ang_bin(t):
    return int(np.clip(np.rint((t - AMIN) / ANG_STEP), 0, NANG - 1))


def ang_value(k):
    return AMIN + k * ANG_STEP


def vol_bin(v):
    u = (np.log(v) - np.log(VMIN)) / (np.log(VMAX) - np.log(VMIN))
    return int(np.clip(np.floor(u * NV), 0, NV - 1))


def vol_value(k, rng=None):
    u = (k + (rng.random() if rng is not None else 0.5)) / NV
    return float(np.exp(np.log(VMIN) + u * (np.log(VMAX) - np.log(VMIN))))


def cell_volume(p):
    ca, cb, cg = (math.cos(math.radians(t)) for t in p[3:])
    return float(p[0] * p[1] * p[2] * math.sqrt(max(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg, 1e-12)))


def encode(Z, params):
    """Elements Z (any order) and cell parameters (a, b, c, alpha, beta, gamma) -> token list."""
    zs, cs = np.unique(np.asarray(Z), return_counts=True)
    toks = [BOS]
    for z, c in sorted(zip(zs.tolist(), cs.tolist()), reverse=True):
        toks += [EL0 + z - 1, CNT0 + c - 1]
    toks.append(SEP)
    toks.append(V0 + vol_bin(cell_volume(params) / len(Z)))
    toks += [LEN0 + len_bin(v) for v in params[:3]] + [ANG0 + ang_bin(v) for v in params[3:]]
    toks.append(EOS)
    return toks


def decode(toks, rng=None):
    """Token list -> (composition {Z: count}, cell parameters (6,) scaled to the volume N x V), or None if malformed.
    With rng, the lengths and V are drawn uniformly within their bins, else taken at the bin centres."""
    comp, i = {}, 1
    try:
        while toks[i] != SEP:
            z, c = toks[i] - EL0 + 1, toks[i + 1] - CNT0 + 1
            if not (1 <= z <= ZMAX and 1 <= c <= NMAX):
                return None
            comp[z] = c
            i += 2
        v = toks[i + 1] - V0
        lat = toks[i + 2 : i + 8]
        if not (0 <= v < NV) or len(lat) != 6:
            return None
        p = [len_value(t - LEN0, rng) for t in lat[:3]] + [ang_value(t - ANG0) for t in lat[3:]]
        s = (sum(comp.values()) * vol_value(v, rng) / cell_volume(p)) ** (1 / 3)
        return comp, np.array([p[0] * s, p[1] * s, p[2] * s] + p[3:])
    except IndexError:
        return None


def to_structure_input(comp, params):
    """Composition {Z: count} and cell parameters -> (elements Z, Niggli-reduced parameters, lattice matrix)."""
    from pymatgen.core import Lattice

    p = np.array(Lattice.from_parameters(*params).get_niggli_reduced_lattice().parameters, float)
    Z = np.concatenate([np.full(c, z, np.int64) for z, c in sorted(comp.items())])
    return Z, p, lattice_matrix(p)


def seq_feats(toks):
    """(B, T) tokens -> (B, T, 3): log(1 + atoms so far), log(1 + non-hydrogen atoms so far), position after SEP / 7."""
    is_cnt = (toks >= CNT0) & (toks < LEN0)
    cnt = torch.where(is_cnt, toks - CNT0 + 1, torch.zeros_like(toks)).float()
    prev = torch.cat([torch.zeros_like(toks[:, :1]), toks[:, :-1]], 1)
    heavy = cnt * (prev != EL0).float()
    after = torch.cumsum((toks == SEP).long(), 1)
    lat_pos = torch.where(after > 0, torch.cumsum((after > 0).long(), 1) - 1, torch.zeros_like(toks)).float()
    return torch.stack([torch.log1p(torch.cumsum(cnt, 1)), torch.log1p(torch.cumsum(heavy, 1)), lat_pos / 7.0], -1)


@dataclass
class Stage1Config:
    """Architecture of stage 1; the defaults are the paper's (3.9M parameters)."""

    d: int = 256
    heads: int = 8
    layers: int = 4
    dropout: float = 0.2


def config_dict(c):
    return asdict(c)


class Block(nn.Module):
    """Pre-LN causal self-attention block."""

    def __init__(self, c):
        super().__init__()
        self.h = c.heads
        self.ln1, self.ln2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv, self.o = nn.Linear(c.d, 3 * c.d), nn.Linear(c.d, c.d)
        self.mlp = nn.Sequential(nn.Linear(c.d, 4 * c.d), nn.GELU(), nn.Linear(4 * c.d, c.d))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(D // self.h)
        a = a.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + self.drop(self.o((self.drop(a) @ v).transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class Stage1Net(nn.Module):
    """Token, position and running-count embeddings, `layers` causal blocks (a learned vector is added to the stream
    after the first block) and the next-token logits."""

    def __init__(self, c: Stage1Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(VOCAB, c.d)
        self.pos = nn.Embedding(MAXLEN, c.d)
        self.feat = nn.Linear(3, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.mid_emb = nn.Parameter(torch.zeros(c.d))
        self.ln = nn.LayerNorm(c.d)
        self.out = nn.Linear(c.d, VOCAB)

    def forward(self, toks):
        T = toks.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool, device=toks.device).tril()
        x = self.tok(toks) + self.pos(torch.arange(T, device=toks.device)) + self.feat(seq_feats(toks))
        x = self.blocks[0](x, mask)
        x = x + self.mid_emb
        for b in self.blocks[1:]:
            x = b(x, mask)
        return self.out(self.ln(x))


def load_stage1(path, device="cpu"):
    """A stage-1 model file -> the network in eval mode on `device`, and the file's dict."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Stage1Net(Stage1Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def load_tokens(split, nmax=NMAX):
    """The token sequences of the QMOF structures of a split ("train", "val" or "test") with at most nmax atoms."""
    s = structures()
    return [encode(s[q]["Z"], np.asarray(s[q]["params"], float)) for q in split_ids(split, nmax)]


def batchify(seqs):
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return x


def stage1_loss(model, toks):
    """Next-token cross-entropy: the mean over tokens, and the summed losses of the composition, the volume and the
    cell-shape tokens."""
    lg = model(toks[:, :-1])
    tgt = toks[:, 1:]
    ce = F.cross_entropy(lg.reshape(-1, VOCAB).float(), tgt.reshape(-1), ignore_index=PAD, reduction="none").view(
        tgt.shape)
    ok = tgt != PAD
    vol = (tgt >= V0) & ok
    lat = (tgt >= LEN0) & (tgt < V0) & ok
    comp = ok & ~lat & ~vol
    return ce[ok].mean(), {"comp": float(ce[comp].sum()), "vol": float(ce[vol].sum()), "lat": float(ce[lat].sum()),
                           "n": int(tgt.shape[0])}


@torch.no_grad()
def evaluate(model, seqs, dev, bs=512):
    """Validation negative log-likelihood per sequence, in total and by segment."""
    model.eval()
    tot = {"comp": 0.0, "vol": 0.0, "lat": 0.0, "n": 0}
    for i in range(0, len(seqs), bs):
        _, st = stage1_loss(model, batchify(seqs[i : i + bs]).to(dev))
        for k in tot:
            tot[k] += st[k]
    model.train()
    return {"nll_comp": tot["comp"] / tot["n"], "nll_vol": tot["vol"] / tot["n"], "nll_lat": tot["lat"] / tot["n"],
            "nll": (tot["comp"] + tot["vol"] + tot["lat"]) / tot["n"]}


def _grammar(toks, last_z, total, dev):
    """Allowed next tokens (VOCAB,) of one sequence, and the number of tokens after SEP (-1 before SEP)."""
    m = torch.zeros(VOCAB, dtype=torch.bool, device=dev)
    t = toks[-1]
    if SEP in toks:
        n_lat = len(toks) - 1 - toks.index(SEP)
        if n_lat == 0:
            m[V0 : V0 + NV] = True
        elif n_lat < 4:
            m[LEN0 : LEN0 + NLEN] = True
        elif n_lat < 7:
            m[ANG0 : ANG0 + NANG] = True
        else:
            m[EOS] = True
        return m, n_lat
    if EL0 <= t < CNT0:
        m[CNT0 : CNT0 + max(NMAX - total, 0)] = True
        return m, -1
    hi = last_z - 1 if last_z is not None else ZMAX
    if hi >= 1 and total < NMAX:
        m[EL0 : EL0 + hi] = True
    if last_z is not None:
        m[SEP] = True
    return m, -1


@torch.no_grad()
def sample(model, n, gen, dev="cpu"):
    """n token sequences by ancestral sampling under the grammar masks."""
    model.eval()
    seqs = [[BOS] for _ in range(n)]
    st = [[None, 0] for _ in range(n)]
    done = [False] * n
    gam = torch.cos(torch.deg2rad(AMIN + ANG_STEP * torch.arange(NANG, device=dev, dtype=torch.float64)))
    for _ in range(MAXLEN - 1):
        if all(done):
            break
        T = max(len(s) for s in seqs)
        x = torch.full((n, T), PAD, dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, device=dev)
        lg = model(x).float()
        for i, s in enumerate(seqs):
            if done[i]:
                continue
            l_ = lg[i, len(s) - 1]
            m, n_lat = _grammar(s, st[i][0], st[i][1], dev)
            if n_lat == 6:
                ca, cb = (math.cos(math.radians(ang_value(t - ANG0))) for t in s[-2:])
                m[ANG0 : ANG0 + NANG] &= 1 - ca * ca - cb * cb - gam * gam + 2 * ca * cb * gam >= VOL_MIN**2
            l_ = l_.masked_fill(~m, float("-inf"))
            t = int(torch.multinomial(l_.softmax(-1), 1, generator=gen))
            s.append(t)
            if EL0 <= t < CNT0:
                st[i][0] = t - EL0 + 1
            elif CNT0 <= t < LEN0:
                st[i][1] += t - CNT0 + 1
            if t == EOS:
                done[i] = True
    return seqs
