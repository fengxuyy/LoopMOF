"""Stage 2 of LoopMOF: a looped diffusion model over atom positions and an explicit bond graph.

Given the composition and the cell, stage 2 generates the fractional coordinates of every atom together with the bond
graph. The network is a pre-LN transformer over one token per atom and one cell token, conditioned on the noise level
by adaptive layer norm (adaLN-Zero), with a pair representation z that is updated by triangle multiplications.
Attention is biased by radial features of minimum-image distances, by the noisy bond bits and by z, and its values
carry relative directions and periodic Fourier features of fractional differences, so the network sees no absolute
positions.

The layers form head blocks, looped blocks and tail blocks. The looped blocks and one pair block share their weights
and run `loops` times per network call. After every loop an EGNN-style readout proposes a position estimate and a pair
head proposes a bond estimate; the carried estimate moves part of the way (a learned damping lambda(sigma)), and the
distance, periodic-difference and bond channels are recomputed from it, so each loop sees the geometry and bonds that
the previous loop produced next to the unchanged noisy input. The tail applies the readout once more and returns the
output. The previous sampling step's output enters as self-conditioning.

Positions are diffused with isotropic Gaussian noise of level sigma (A per Cartesian axis), on a geometric grid from
sigma_min to sigma_max = sigma_max_rel x the longest lattice vector. Each bond bit survives with probability
exp(-(sigma / sigma_e)^2) and is otherwise redrawn at the data's bond density (the marginal transition of DiGress).
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from loopmof.geometry import inv3, lattice_feats, min_image

PT_ATOM, PT_CELL, PT_SELF = range(3)

MID_FRAC = 0.5
MID_BAND = (0.3, 3.0)
S0 = 0.5
AUX_W = 0.5
BOND_W = 0.5


@dataclass
class Stage2Config:
    """Architecture of stage 2. The defaults are the paper's final layout (189M parameters)."""

    d: int = 1280
    heads: int = 20
    n_head: int = 1
    n_mid: int = 4
    n_tail: int = 1
    loops: int = 4
    d_z: int = 384
    mlp: int = 4
    n_rbf: int = 32
    r_max: float = 10.0
    n_dir: int = 8
    r_dir: float = 6.0
    n_ff: int = 6
    zmax: int = 100
    d_pair: int = 128
    n_vec: int = 16
    r_vec: float = 6.0
    sigma_min: float = 0.03
    sigma_max_rel: float = 0.6
    sigma_e: float = 1.5
    deg: float = 2.3


def config_dict(c):
    return asdict(c)


def load_stage2(path, device="cpu"):
    """A stage-2 model file (or training checkpoint) -> the network in eval mode on `device`, and the file's dict."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Stage2Net(Stage2Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


# ---------------------------------------------------------------------------------------------------- noise
def sigma_max(c, L):
    return c.sigma_max_rel * L.norm(dim=-1).max(-1).values


def sigma_at(c, t, L):
    """Noise level at t in [0, 1] on the geometric grid from sigma_min to sigma_max."""
    smax = sigma_max(c, L)
    return c.sigma_min * (smax / c.sigma_min) ** t


def add_noise(x, L, pad, sigma, gen=None):
    """Fractional coordinates (B, N, 3) plus Gaussian noise of level sigma (A per axis), mean translation removed."""
    eps = torch.randn(x.shape, device=x.device, generator=gen)
    eps = eps * (sigma[:, None, None] if sigma.dim() == 1 else sigma[..., None])
    eps = eps.masked_fill(pad[..., None], 0)
    n = (~pad).sum(1).clamp(min=1)
    eps = (eps - eps.sum(1, keepdim=True) / n[:, None, None]).masked_fill(pad[..., None], 0)
    return torch.remainder(x + eps @ inv3(L), 1.0)


def bond_keep(c, sigma):
    """Probability that a bond bit survives the noise at level sigma."""
    return torch.exp(-((sigma / c.sigma_e) ** 2))


def bond_density(c, pad):
    """The data's bond density per structure: mean degree / (N - 1)."""
    n = (~pad).sum(1).float()
    return (c.deg / (n - 1).clamp(min=1)).clamp(max=0.5)


def symmetric(e, pad):
    e = torch.triu(e, 1)
    ok = ~pad[:, :, None] & ~pad[:, None, :]
    return (e + e.transpose(1, 2)) * ok.float()


def noise_bonds(E0, keep, rho, pad, gen=None):
    """Bond bits (B, N, N): each bit of E0 survives with probability `keep`, else it is redrawn at density rho."""
    ab = keep[:, None, None] if keep.dim() == 1 else keep
    p1 = ab * E0.float() + (1 - ab) * rho[:, None, None]
    u = torch.rand(E0.shape, device=E0.device, generator=gen)
    return symmetric((u < p1).float(), pad)


def fourier_frac(df, n_ff):
    f = 2.0 ** torch.arange(n_ff, device=df.device) * 2 * math.pi
    a = df[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


# ---------------------------------------------------------------------------------------------------- network
class TriMul(nn.Module):
    """Gated triangle multiplicative update of the pair representation (outgoing or incoming edges)."""

    def __init__(self, dz, outgoing):
        super().__init__()
        self.outgoing = outgoing
        self.ln = nn.LayerNorm(dz)
        self.ab = nn.Linear(dz, 4 * dz)
        self.g = nn.Linear(dz, dz)
        self.lno = nn.LayerNorm(dz)
        self.o = nn.Linear(dz, dz)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, z, m2):
        u = self.ln(z)
        a, ag, b, bg = self.ab(u).chunk(4, -1)
        a = a * torch.sigmoid(ag) * m2[..., None]
        b = b * torch.sigmoid(bg) * m2[..., None]
        if self.outgoing:
            t = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            t = torch.einsum("bkic,bkjc->bijc", a, b)
        return torch.sigmoid(self.g(u)) * self.o(self.lno(t))


class PairBlock(nn.Module):
    """Update of z from the pair features, the outer product of the atom states, the noise level and two triangle
    multiplications, followed by a transition MLP."""

    def __init__(self, c, n_bias):
        super().__init__()
        dz = c.d_z
        self.inp = nn.Linear(n_bias, dz, bias=False)
        self.ln_h = nn.LayerNorm(c.d)
        self.oa = nn.Linear(c.d, dz)
        self.ob = nn.Linear(c.d, dz)
        self.oo = nn.Linear(dz, dz)
        self.cond = nn.Linear(c.d, dz)
        self.tri = nn.ModuleList([TriMul(dz, True), TriMul(dz, False)])
        self.ln_t = nn.LayerNorm(dz)
        self.t1 = nn.Linear(dz, 2 * dz)
        self.t2 = nn.Linear(2 * dz, dz)
        nn.init.zeros_(self.t2.weight)
        nn.init.zeros_(self.t2.bias)

    def forward(self, z, h, cond, pin, m2):
        hn = self.ln_h(h)
        cc = self.cond(cond)[:, None, None]
        z = z + self.inp(pin) + self.oo(self.oa(hn)[:, :, None] * self.ob(hn)[:, None]) + cc
        z = z * m2[..., None]
        for t in self.tri:
            z = z + t(z, m2)
        z = z + self.t2(F.gelu(self.t1(self.ln_t(z))))
        return z * m2[..., None]


class Block(nn.Module):
    """Transformer block with adaLN-Zero conditioning. The attention logits get a bias from the pair features, the
    token types and z; the values carry the relative directions and periodic Fourier features (psi)."""

    def __init__(self, c, n_bias, n_psi):
        super().__init__()
        self.h = c.heads
        self.ln1 = nn.LayerNorm(c.d, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(c.d, elementwise_affine=False)
        self.mod = nn.Linear(c.d, 6 * c.d)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.o = nn.Linear(c.d, c.d)
        self.ff = nn.Sequential(nn.Linear(c.d, c.mlp * c.d), nn.GELU(), nn.Linear(c.mlp * c.d, c.d))
        self.bias = nn.Linear(n_bias, c.heads, bias=False)
        self.ptype = nn.Embedding(3, c.heads)
        self.rel = nn.Parameter(torch.randn(c.heads, n_psi, c.d // c.heads) * 0.02)
        self.zproj = nn.Linear(c.d_z, c.heads, bias=False)
        nn.init.zeros_(self.zproj.weight)

    def forward(self, x, cond, bf, pt, psi, pad, z):
        B, T, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(cond)[:, None].chunk(6, -1)
        bias = (self.bias(bf) + self.ptype(pt)).permute(0, 3, 1, 2).float()
        bias = bias.clone()
        bias[:, :, 1:, 1:] = bias[:, :, 1:, 1:] + self.zproj(z).permute(0, 3, 1, 2).float()
        u = self.ln1(x) * (1 + sc1) + sh1
        q, k, v = self.qkv(u).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        s = q.float() @ k.float().transpose(-1, -2) / math.sqrt(D // self.h) + bias
        s = s.masked_fill(pad[:, None, None, :], -1e9)
        a = torch.softmax(s, -1)
        y = (a.to(v.dtype) @ v).float() + torch.einsum(
            "bhif,hfd->bhid", torch.einsum("bhij,bijf->bhif", a, psi), self.rel.float()
        )
        y = y.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + g1 * self.o(y)
        return x + g2 * self.ff(self.ln2(x) * (1 + sc2) + sh2)


class Stage2Net(nn.Module):
    """The looped network of one sampling step (Figure 2 of the paper).

    forward(Z, x, L, pad, sigma, loops, sc, et) takes element numbers Z (B, N), noisy fractional coordinates x
    (B, N, 3), lattices L (B, 3, 3) with the vectors as rows, the padding mask pad (B, N), the noise levels sigma (B,),
    the number of loops, the self-conditioning input sc = (position estimate, bond probabilities) of the previous
    step or None, and the noisy bond bits et (B, N, N). It returns the output position estimate y (fractional, not
    wrapped), the bond logits, and the estimates after each loop (aux_y, aux_bond)."""

    def __init__(self, c: Stage2Config):
        super().__init__()
        self.c = c
        self.checkpoint_loops = False
        n_bias = c.n_rbf * 2 + 2
        n_psi = 3 * c.n_dir + 6 * c.n_ff * 2
        self.z = nn.Embedding(c.zmax + 1, c.d)
        self.cell = nn.Sequential(nn.Linear(8, c.d), nn.GELU(), nn.Linear(c.d, c.d))
        self.noise = nn.Sequential(nn.Linear(64, c.d), nn.GELU(), nn.Linear(c.d, c.d))
        self.sc_tok = nn.Linear(4, c.d)
        self.head = nn.ModuleList(Block(c, n_bias, n_psi) for _ in range(c.n_head))
        self.mid = nn.ModuleList(Block(c, n_bias, n_psi) for _ in range(c.n_mid))
        self.tail = nn.ModuleList(Block(c, n_bias, n_psi) for _ in range(c.n_tail))
        self.ln = nn.LayerNorm(c.d, elementwise_affine=False)
        self.fmod = nn.Linear(c.d, 2 * c.d)
        nn.init.zeros_(self.fmod.weight)
        nn.init.zeros_(self.fmod.bias)
        self.pa = nn.Linear(c.d, c.d_pair)
        self.pb = nn.Linear(c.d, c.d_pair, bias=False)
        self.pr = nn.Linear(n_bias, c.d_pair, bias=False)
        self.zin = nn.Linear(n_bias, c.d_z)
        self.pairs = nn.ModuleList([PairBlock(c, n_bias)])
        self.pz = nn.Linear(c.d_z, c.d_pair, bias=False)
        nn.init.zeros_(self.pz.weight)
        self.pout = nn.Sequential(nn.GELU(), nn.Linear(c.d_pair, c.n_vec))
        self.vmix = nn.Linear(c.n_vec, 1, bias=False)
        self.bond = nn.Sequential(nn.Linear(c.d_pair, c.d_pair), nn.GELU(), nn.Linear(c.d_pair, 1))
        nn.init.zeros_(self.bond[2].weight)
        nn.init.constant_(self.bond[2].bias, math.log(c.deg / 90))
        self.damp = nn.Linear(c.d, 1)
        nn.init.zeros_(self.damp.weight)
        nn.init.zeros_(self.damp.bias)
        self.register_buffer("mu", torch.linspace(0, c.r_max, c.n_rbf), persistent=False)
        self.register_buffer("mu_dir", torch.linspace(0, c.r_dir, c.n_dir), persistent=False)
        self.register_buffer("nf", 2.0 ** torch.arange(8).float() * 0.25, persistent=False)

    def noise_feats(self, sigma, L):
        u = torch.cat([torch.log(sigma)[:, None], torch.log(sigma[:, None] / L.norm(dim=-1))], -1)
        a = u[..., None] * self.nf
        return torch.cat([a.sin(), a.cos()], -1).flatten(-2)

    def pair_feats(self, x, L, pad):
        """Radial basis of the minimum-image distances, and the value features: radial-weighted directions and
        periodic Fourier features of the fractional differences."""
        c = self.c
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            df = x[:, None, :, :].float() - x[:, :, None, :].float()
            v = min_image(df, L)
            dist = v.norm(dim=-1)
            ok = (~pad[:, :, None] & ~pad[:, None, :]).float()
            rbf = torch.exp(-((dist[..., None] - self.mu) ** 2) / (2 * (c.r_max / c.n_rbf) ** 2)) * ok[..., None]
            rb = torch.exp(-((dist[..., None] - self.mu_dir) ** 2) / (2 * (c.r_dir / c.n_dir) ** 2))
            u = v / dist.clamp(min=1e-06)[..., None]
            cart = (u[..., :, None] * rb[..., None, :]).flatten(-2)
            ff = fourier_frac(df - torch.round(df), c.n_ff)
            return rbf, torch.cat([cart, ff], -1) * ok[..., None]

    def est_feats(self, y, L, pad):
        """Distance and periodic channels recomputed from a position estimate."""
        r, p = self.pair_feats(y, L, pad)
        return r, p[..., 3 * self.c.n_dir :]

    @staticmethod
    def grid(f):
        """Pair features (B, N, N, F) -> (B, N + 1, N + 1, F), zero for the cell token."""
        B, N = f.shape[:2]
        g = f.new_zeros(B, N + 1, N + 1, f.shape[-1])
        g[:, 1:, 1:] = f
        return g

    def readout(self, h, cond, bf, y, L, pad, z):
        """EGNN-style position update of the estimate y and the bond logits, from the atom states h and z."""
        c = self.c
        B, N = pad.shape
        dev = pad.device
        sh, scl = self.fmod(cond)[:, None].chunk(2, -1)
        a = self.ln(h[:, 1:]) * (1 + scl) + sh
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            yd = y.detach().float()
            vec = min_image(yd[:, None, :, :] - yd[:, :, None, :], L)
            dist = vec.norm(dim=-1)
        pre = self.pa(a)[:, :, None] + self.pb(a)[:, None] + self.pr(bf[:, 1:, 1:]) + self.pz(z)
        phi = self.pout(pre).float()
        bl = self.bond(pre).squeeze(-1).float()
        bl = 0.5 * (bl + bl.transpose(1, 2))
        with torch.autocast(device_type=dev.type, enabled=False):
            cut = 0.5 * (torch.cos(math.pi * (dist / c.r_vec).clamp(max=1.0)) + 1)
            cut = cut * (~pad[:, :, None] & ~pad[:, None, :]).float() * (1 - torch.eye(N, device=dev))
            V = torch.einsum("bijc,bijk->bick", phi * cut[..., None], vec) / (1 + cut.sum(-1))[..., None, None]
            y_new = y.float() + (self.vmix.weight.float() @ V).squeeze(-2) @ inv3(L.float())
        return y_new, bl

    def forward(self, Z, x, L, pad, sigma, loops=None, sc=None, et=None):
        c = self.c
        B, N = Z.shape
        dev = Z.device
        cond = self.noise(self.noise_feats(sigma, L))
        rbf, psi = self.pair_feats(x, L, pad)
        e = self.z(Z)
        y = x.float()
        ok = (~pad[:, :, None] & ~pad[:, None, :]).float()
        pe = sc[1].float() if sc is not None else torch.zeros(B, N, N, device=dev)
        ef = torch.stack([et.float(), pe], -1) * ok[..., None]
        if sc is None:
            rbf2, psi2 = torch.zeros_like(rbf), torch.zeros(B, N, N, 6 * c.n_ff, device=dev)
            tok = torch.zeros(B, N, 4, device=dev)
        else:
            rbf2, psi2 = self.est_feats(sc[0], L, pad)
            tok = torch.ones(B, N, 4, device=dev)
            y = sc[0].float()
        e = e + self.sc_tok(tok)
        ps = self.grid(torch.cat([psi, psi2], -1))
        bf = self.grid(torch.cat([rbf, rbf2, ef], -1))
        h = torch.cat([self.cell(lattice_feats(L, (~pad).sum(1)))[:, None], e], 1)
        T = N + 1
        pt = torch.full((B, T, T), PT_CELL, dtype=torch.long, device=dev)
        pt[:, 1:, 1:] = PT_ATOM
        pt[:, torch.arange(1, T), torch.arange(1, T)] = PT_SELF
        padx = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), pad], 1)
        z = self.zin(bf[:, 1:, 1:]) * ok[..., None]
        for blk in self.head:
            h = blk(h, cond, bf, pt, ps, padx, z)
        aux_y, aux_bond = [], []
        ck = self.training and torch.is_grad_enabled() and self.checkpoint_loops

        def run(f, *a):
            return _checkpoint(f, *a, use_reentrant=False) if ck else f(*a)

        for _ in range(c.loops if loops is None else int(loops)):
            for blk in self.mid:
                h = run(blk, h, cond, bf, pt, ps, padx, z)
            for pbk in self.pairs:
                z = run(pbk, z, h[:, 1:], cond, bf[:, 1:, 1:], ok)
            y_loop, bl = self.readout(h, cond, bf, y, L, pad, z)
            aux_y.append(y_loop)
            aux_bond.append(bl)
            lam = torch.sigmoid(self.damp(cond).float())[:, :, None]
            y = y + lam * (y_loop - y)
            rbf2, psi2 = self.est_feats(torch.remainder(y.detach(), 1.0), L, pad)
            ef = torch.stack([et.float(), torch.sigmoid(bl.detach())], -1) * ok[..., None]
            bf, ps = self.grid(torch.cat([rbf, rbf2, ef], -1)), self.grid(torch.cat([psi, psi2], -1))
        for blk in self.tail:
            h = blk(h, cond, bf, pt, ps, padx, z)
        y_out, bl = self.readout(h, cond, bf, y, L, pad, z)
        return {"y": y_out, "bond": bl, "aux_y": aux_y, "aux_bond": aux_bond}

    def damping(self, sigma, L):
        """The learned damping lambda(sigma) of each structure (B,)."""
        cond = self.noise(self.noise_feats(sigma, L))
        return torch.sigmoid(self.damp(cond).float())[:, 0]


# ---------------------------------------------------------------------------------------------------- training
@torch.no_grad()
def reassign_targets(x, xt, Z, L, pad, return_perm=False):
    """Optimal-transport reassignment of the targets among atoms of the same element (squared minimum-image
    distance to the noisy positions xt)."""
    from scipy.optimize import linear_sum_assignment

    D = (min_image(x[:, None, :, :].float() - xt[:, :, None, :].float(), L.float()) ** 2).sum(-1)
    Dn, Zn, pn = D.cpu().numpy(), Z.cpu().numpy(), pad.cpu().numpy()
    perm = torch.arange(x.shape[1], device=x.device).repeat(x.shape[0], 1)
    pc = perm.cpu().numpy()
    for b in range(x.shape[0]):
        zb = Zn[b]
        for z in set(zb[~pn[b]].tolist()):
            i = ((zb == z) & ~pn[b]).nonzero()[0]
            if len(i) < 2:
                continue
            r, c = linear_sum_assignment(Dn[b][np.ix_(i, i)])
            pc[b, i[r]] = i[c]
    perm = torch.from_numpy(pc).to(x.device)
    xp = torch.gather(x, 1, perm[..., None].expand(-1, -1, 3))
    return (xp, perm) if return_perm else xp


def _permute_pairs(E, perm):
    N = E.shape[1]
    return torch.gather(torch.gather(E, 1, perm[..., None].expand(-1, -1, N)), 2, perm[:, None, :].expand(-1, N, -1))


def stage2_loss(model, batch, loops=None, use_sc=False, gen=None, sigma_fixed=None, reassign=False, self_floor=0.0):
    """Training loss of one batch: the weighted position error of the output and of every loop's estimate and the
    bond cross-entropy of each, l = |y - pi(x0)|^2 / (sigma^2 + S0^2) + 0.5 BCE, L = l_out + 0.5 mean_k l_k.

    batch: Z, x (target fractional coordinates), L, pad, E (target bond bits); fine-tuning pairs add xs (the source
    structure that is noised instead of x), Es (its bonds) and has_s, and repair pairs a noise band (band, A).
    A pair whose sigma falls below self_floor is noised from its target instead (the equilibrium floor).
    Half of the structures draw sigma log-uniformly in MID_BAND, the others on the full grid.
    Returns the loss and statistics (summed squared error, atoms, bond confusion counts, per-atom errors)."""
    Z, x, L, pad = batch["Z"], batch["x"], batch["L"], batch["pad"]
    B, N = Z.shape
    dev = Z.device
    net = model.module if hasattr(model, "module") else model
    if sigma_fixed is not None:
        sigma = torch.full((B,), float(sigma_fixed), device=dev)
    else:
        t = torch.rand(B, device=dev, generator=gen)
        sigma = sigma_at(net.c, t, L)
        m = torch.rand(B, device=dev, generator=gen) < MID_FRAC
        lo, hi = MID_BAND
        sm = torch.exp(math.log(lo) + math.log(hi / lo) * torch.rand(B, device=dev, generator=gen))
        sigma = torch.where(m, torch.minimum(sm, sigma_max(net.c, L)), sigma)
        if "band" in batch:
            bd = batch["band"].to(dev).float()
            m = bd[:, 0] > 0
            if bool(m.any()):
                lo_b, hi_b = bd[:, 0].clamp(min=0.001), bd[:, 1].clamp(min=0.001)
                sb = torch.exp(torch.log(lo_b) + torch.log(hi_b / lo_b) * torch.rand(B, device=dev, generator=gen))
                sigma = torch.where(m, torch.minimum(sb, sigma_max(net.c, L)), sigma)
    has_s = batch["has_s"] if "has_s" in batch and bool(batch["has_s"].any()) else None
    if has_s is not None and self_floor > 0:
        has_s = has_s & (sigma >= self_floor)
        has_s = has_s if bool(has_s.any()) else None
    xsrc = x if has_s is None else torch.where(has_s[:, None, None], batch["xs"].to(x.dtype), x)
    xt = add_noise(xsrc, L, pad, sigma, gen)
    E0 = batch["E"].float()
    if reassign:
        x, perm = reassign_targets(x, xt, Z, L, pad, return_perm=True)
        E0 = _permute_pairs(E0, perm)
    Esrc = E0
    if has_s is not None:
        Es = batch["Es"].float()
        if reassign:
            Es = _permute_pairs(Es, perm)
        Esrc = torch.where(has_s[:, None, None], Es, E0)
    et = noise_bonds(Esrc, bond_keep(net.c, sigma), bond_density(net.c, pad), pad, gen)
    sc = None
    if use_sc:
        with torch.no_grad():
            o = net(Z, xt, L, pad, sigma, loops=loops, et=et)
            sc = (torch.remainder(o["y"].float(), 1.0), torch.sigmoid(o["bond"]))
        torch.clear_autocast_cache()
    o = model(Z, xt, L, pad, sigma, loops=loops, sc=sc, et=et)
    m = ~pad
    with torch.autocast(device_type=dev.type, enabled=False):
        w = (1.0 / (sigma.float() ** 2 + S0**2))[:, None]

        def sq_err(yy):
            return (min_image(yy.float() - x.float(), L.float()) ** 2).sum(-1) * w

        e2 = sq_err(o["y"])
        loss = (e2 * m).sum() / m.sum()
        loss = loss + AUX_W * sum((sq_err(a) * m).sum() for a in o["aux_y"]) / (len(o["aux_y"]) * m.sum())
        okb = (m[:, :, None] & m[:, None, :] & ~torch.eye(N, dtype=torch.bool, device=dev)).float()

        def bce(bl):
            return (F.binary_cross_entropy_with_logits(bl.float(), E0, reduction="none") * okb).sum() / (2 * m.sum())

        lb = bce(o["bond"])
        loss = loss + BOND_W * lb
        loss = loss + BOND_W * AUX_W * sum(bce(a) for a in o["aux_bond"]) / len(o["aux_bond"])
        with torch.no_grad():
            pr, tb = (o["bond"] > 0).float() * okb, E0 * okb
            bst = {
                "bce": float(lb) * float(m.sum()),
                "btp": float((pr * tb).sum()) / 2,
                "bfp": float((pr * (1 - tb)).sum()) / 2,
                "bfn": float(((1 - pr) * tb).sum()) / 2,
            }
    with torch.no_grad():
        err = min_image(torch.remainder(o["y"].float(), 1.0) - x.float(), L.float()).norm(dim=-1)
    stats = {
        "sse": float((e2 * m).sum()),
        "n": int(m.sum()),
        "hit": int(((err < 0.1) & m).sum()),
        "err": err[m].detach().cpu().numpy(),
        "sigma": sigma.detach().cpu().numpy(),
        **bst,
    }
    return loss, stats


# ---------------------------------------------------------------------------------------------------- sampling
def schedule(c, sigma_start, window, band=None):
    """Noise levels of every sampling step (S, B) and the steps that restart (S,).

    window = (hi, lo, K, n1, nw, nf): descend from sigma_start to lo in n1 steps, run K window restarts (re-noise to
    hi, nw steps back to lo), then nf steps down to sigma_min. band = (hb, lb, kb, nb) inserts kb band restarts
    (re-noise to hb, nb steps back to lb) when the first descent passes lb."""
    dev = sigma_start.device
    hi, lo, K, n1, nw, nf = window

    def geom(a, b, n):
        t = torch.linspace(0, 1, int(n), device=dev)[:, None]
        return a * (b / a) ** t

    hi_t, lo_t = torch.full_like(sigma_start, hi), torch.full_like(sigma_start, lo)
    pre, bjump = [geom(sigma_start, lo_t, n1)], []
    if band is not None:
        hb, lb, kb, nbw = band
        smed = float(sigma_start.float().median())
        na = max(2, int(round(int(n1) * math.log(smed / lb) / math.log(smed / lo)))) if smed > lb else 2
        hb_t, lb_t = torch.full_like(sigma_start, hb), torch.full_like(sigma_start, lb)
        pre = [geom(sigma_start, lb_t, na)]
        for _ in range(int(kb)):
            bjump.append(sum(x.shape[0] for x in pre))
            pre.append(geom(hb_t, lb_t, int(nbw)))
        pre.append(geom(lb_t, lo_t, max(2, int(n1) - na + 1))[1:])
    off = sum(x.shape[0] for x in pre)
    segs = pre + [geom(hi_t, lo_t, nw) for _ in range(int(K))]
    segs.append(geom(lo_t, torch.full_like(sigma_start, c.sigma_min), int(nf) + 1)[1:])
    sig = torch.cat(segs, 0)
    jump = torch.zeros(sig.shape[0], dtype=torch.bool, device=dev)
    for j in bjump:
        jump[j] = True
    for i in range(int(K)):
        jump[off + i * int(nw)] = True
    return sig, jump


@torch.no_grad()
def sample(model, Z, L, pad, window, band=None, loops=None, x_init=None, sigma_start=None, e_init=None, fixed=None,
           gen=None, fork=None):
    """Generate positions and bonds for compositions Z in cells L (padding mask pad).

    Each step runs the network once, draws clean bond bits from its bond probabilities and noises the positions and
    bits to the next level (ancestral step). A restart re-noises the clean estimate to a higher level. Starting from
    noise at sigma_max, or from x_init at sigma_start (refinement, with the bonds e_init). fixed = (mask, positions)
    holds the masked atoms at the given positions (noised to every level on the way). fork = (level, seed[, info])
    reseeds the generator at the first step whose batch-median level is at or below `level` within the first descent
    (the state and the noise level of each structure at that step are stored in the dict info["x"], info["sigma"]).
    Returns the fractional coordinates of the last clean estimate and its bond graph (bond probability > 0.5)."""
    c = model.c
    B, N = Z.shape
    dev = Z.device
    Linv = inv3(L)
    if sigma_start is None:
        sigma_start = sigma_max(c, L)
    xt = torch.rand(B, N, 3, device=dev, generator=gen) if x_init is None else torch.remainder(x_init.float(), 1.0)
    if fixed is not None:
        fmask, fx = fixed[0][:, :, None], fixed[1].float()
        xt = torch.where(fmask, add_noise(fx, L, pad, sigma_start, gen), xt)
    rho = bond_density(c, pad)
    E0 = e_init.float() if e_init is not None else torch.zeros(B, N, N, device=dev)
    E = noise_bonds(E0, bond_keep(c, sigma_start) if e_init is not None else torch.zeros(B, device=dev), rho, pad, gen)
    sig, jump = schedule(c, sigma_start, window, band)
    steps = sig.shape[0]
    fork_k = None
    if fork is not None:
        jl = [k for k in range(steps - 1) if bool(jump[k + 1])]
        med = sig.float().median(1).values
        kk = [k for k in range((jl[0] if jl else steps - 1) + 1) if float(med[k]) <= fork[0]]
        assert kk, f"fork level {fork[0]} A not reached in the first descent"
        fork_k = kk[0]
    sc = None
    for k in range(steps):
        s_t = sig[k]
        if k == fork_k:
            if len(fork) > 2 and fork[2] is not None:
                fork[2]["x"] = xt.float().clone()
                fork[2]["sigma"] = s_t.float().clone()
            gen.manual_seed(int(fork[1]))
        o = model(Z, xt, L, pad, s_t, loops=loops, sc=sc, et=E)
        y = torch.remainder(o["y"].float(), 1.0)
        if fixed is not None:
            y = torch.where(fmask, torch.remainder(fx, 1.0), y)
        pb = torch.sigmoid(o["bond"].float())
        sc = (y, pb)
        if k == steps - 1:
            break
        s_s = sig[k + 1]
        if bool(jump[k + 1]):
            xt = add_noise(y, L, pad, s_s, gen)
            E = noise_bonds(symmetric((pb > 0.5).float(), pad), bond_keep(c, s_s), rho, pad, gen)
            if fixed is not None:
                xt = torch.where(fmask, add_noise(fx, L, pad, s_s, gen), xt)
            continue
        ratio = (s_s / s_t) ** 2
        with torch.autocast(device_type=dev.type, enabled=False):
            d = min_image(xt.float() - y, L)
            cstd = s_s * torch.sqrt((1 - ratio).clamp(min=0))
            coef = torch.sqrt((s_s**2 - cstd**2).clamp(min=0)) / s_t
            mean = y + coef[:, None, None] * d @ Linv
            xt = add_noise(mean, L, pad, cstd, gen)
            e0 = symmetric((torch.rand(pb.shape, device=dev, generator=gen) < pb).float(), pad)
            E = noise_bonds(e0, bond_keep(c, s_s), rho, pad, gen)
            if fixed is not None:
                xt = torch.where(fmask, add_noise(fx, L, pad, s_s, gen), xt)
    if fixed is not None:
        y = torch.where(fmask, torch.remainder(fx, 1.0), y)
    return y, symmetric((pb > 0.5).float(), pad)
