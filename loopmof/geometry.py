"""Periodic geometry: lattices, minimum-image vectors and cell features."""
import torch

IMG = torch.tensor([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], dtype=torch.float32)


def lattice_matrix(params):
    """Cell parameters (a, b, c, alpha, beta, gamma) -> 3x3 lattice matrix with the vectors as rows (pymatgen)."""
    from pymatgen.core import Lattice

    return Lattice.from_parameters(*params).matrix.copy()


def det3(L):
    """Determinants of a batch of 3x3 matrices (B, 3, 3) by the triple product."""
    return (torch.cross(L[:, 0], L[:, 1], dim=-1) * L[:, 2]).sum(-1)


def inv3(L):
    """Inverses of a batch of 3x3 matrices (B, 3, 3) by the adjugate."""
    a, b, c = L[:, 0], L[:, 1], L[:, 2]
    adj = torch.stack([torch.cross(b, c, dim=-1), torch.cross(c, a, dim=-1), torch.cross(a, b, dim=-1)], -1)
    return adj / det3(L)[:, None, None]


def lattice_feats(L, N):
    """Cell features (B, 8): log lengths / N^(1/3), cosines of the angles, log volume per atom and log N."""
    a = L.norm(dim=-1)
    cosang = torch.stack(
        [
            (L[:, 1] * L[:, 2]).sum(-1) / (a[:, 1] * a[:, 2]),
            (L[:, 0] * L[:, 2]).sum(-1) / (a[:, 0] * a[:, 2]),
            (L[:, 0] * L[:, 1]).sum(-1) / (a[:, 0] * a[:, 1]),
        ],
        -1,
    )
    n = N.float().clamp(min=1)
    vol = det3(L).abs()
    return torch.cat([torch.log(a / n[:, None] ** (1 / 3)), cosang, torch.log(vol / n)[:, None], torch.log(n)[:, None]], -1)


def min_image(df, L):
    """Fractional differences (B, ..., 3) -> shortest Cartesian vectors (B, ..., 3) over the 27 neighbouring images.

    Computed in float32 even under autocast, since bfloat16 would round the lattice to about 0.1 A."""
    with torch.autocast(device_type=df.device.type, enabled=False):
        df, L = df.float(), L.float()
        df = df - torch.round(df)
        Lb = L.reshape(L.shape[0], *([1] * (df.dim() - 2)), 3, 3)
        cand = (df.unsqueeze(-2) + IMG.to(df)) @ Lb
        k = (cand**2).sum(-1).argmin(-1)
        return torch.gather(cand, -2, k[..., None, None].expand(*k.shape, 1, 3)).squeeze(-2)
