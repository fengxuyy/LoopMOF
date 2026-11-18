"""Relaxation with a machine-learned potential plus D3(BJ) dispersion, and the graph-kept test.

Evaluation relaxes every sample with Orb-v3 (conservative, infinite neighbours, MPtrj + Alexandria weights) plus
D3(BJ); the stability pairs use MACE-MP-0b3 (medium) plus D3(BJ). Both relax positions and cell with FIRE on the
Frechet cell filter to a maximum force of 0.05 eV/A, for at most 500 steps. A sample keeps its bond graph if the bond
rule of loopmof.bonds gives the same periodic graph (bonded pairs and their lattice translations) after relaxation as
before it.
"""
import time

import numpy as np

from loopmof.bonds import bond_graph

POTENTIALS = ("orb", "mace")
_CALC = {}


def _rocm_det():
    """torch.linalg.det of 3x3 GPU matrices by cofactor expansion (the ROCm wheels lack its GPU kernel)."""
    import torch

    orig = torch.linalg.det

    def det(A, *args, **kw):
        if A.is_cuda and A.shape[-2:] == (3, 3) and not args and not kw:
            a, b, c = A[..., 0, :], A[..., 1, :], A[..., 2, :]
            return (a[..., 0] * (b[..., 1] * c[..., 2] - b[..., 2] * c[..., 1])
                    - a[..., 1] * (b[..., 0] * c[..., 2] - b[..., 2] * c[..., 0])
                    + a[..., 2] * (b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0]))
        return orig(A, *args, **kw)

    torch.linalg.det = torch.det = det


def get_calculator(potential="orb", device="cuda", mace_model=None, orb_weights=None):
    """The potential plus D3(BJ, PBE parameters, 40 bohr cutoff) as one ASE calculator (cached per process).
    orb: Orb-v3 conservative-inf-MPA (orb_weights: a local copy of its checkpoint, else downloaded);
    mace: the MACE-MP-0b3 medium model file mace_model."""
    if potential in _CALC:
        return _CALC[potential]
    import torch
    from ase.calculators.mixing import SumCalculator
    from ase.units import Bohr
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    if torch.version.hip:
        _rocm_det()
    if potential == "orb":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        kw = {"weights_path": str(orb_weights)} if orb_weights else {}  # else orb-models' own download
        orbff = pretrained.orb_v3_conservative_inf_mpa(device=device, precision="float32-high", **kw)
        calc = ORBCalculator(orbff, device=device)
    elif potential == "mace":
        from mace.calculators import MACECalculator

        calc = MACECalculator(model_paths=str(mace_model), device=device, default_dtype="float32")
    else:
        raise ValueError(f"unknown potential {potential!r}")
    d3 = TorchDFTD3Calculator(device=device, xc="pbe", damping="bj", dtype=torch.float32, cutoff=40.0 * Bohr)
    _CALC[potential] = SumCalculator([calc, d3])
    return _CALC[potential]


def relax(atoms, calc, fmax=0.05, steps=500):
    """FIRE on the Frechet cell filter. Returns the relaxed copy of `atoms` and a dict of its convergence."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    atoms = atoms.copy()
    atoms.calc = calc
    t0 = time.time()
    e0 = atoms.get_potential_energy()
    obj = FrechetCellFilter(atoms)
    opt = FIRE(obj, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    e1 = atoms.get_potential_energy()
    info = {
        "converged": converged,
        "steps": int(opt.nsteps),
        "e_init": float(e0),
        "e_final": float(e1),
        "e_per_atom": float(e1) / len(atoms),
        "fmax_final": float(np.sqrt((obj.get_forces() ** 2).sum(axis=1).max())),
        "seconds": time.time() - t0,
    }
    atoms.calc = None
    return atoms, info


def edge_set(i, j, n):
    """Undirected periodic edges {(a, b, image)} with a < b, or a == b and the first nonzero image component > 0."""
    i, j, n = np.asarray(i), np.asarray(j), np.asarray(n)
    swap = i > j
    same = i == j
    if same.any():
        first = np.array([row[np.nonzero(row)[0][0]] if np.any(row) else 0 for row in n[same]])
        s2 = np.zeros_like(swap)
        s2[np.where(same)[0]] = first < 0
        swap = swap | s2
    a = np.where(swap, j, i)
    b = np.where(swap, i, j)
    m = np.where(swap[:, None], -n, n)
    return set(zip(a.tolist(), b.tolist(), map(tuple, m.tolist())))


def graph_edges(lattice, frac, Z):
    """The bond graph of a structure as arrays (i, j, image) with one entry per undirected bond."""
    g = bond_graph(lattice, frac, Z)
    keys = sorted(edge_set(g["i"], g["j"], g["n"]))
    return (np.array([k[0] for k in keys], np.int64), np.array([k[1] for k in keys], np.int64),
            np.array([k[2] for k in keys], np.int64).reshape(-1, 3))


def graph_kept(lattice, frac_unwrapped, Z, ei, ej, en):
    """Whether the relaxed structure (fractional coordinates followed continuously from the start) has the bond
    graph (ei, ej, en) of the structure before relaxation. Returns the test and the wrapped coordinates."""
    w = np.floor(frac_unwrapped).astype(np.int64)
    x = frac_unwrapped - w
    before = edge_set(ei, ej, en + w[ej] - w[ei])
    g = bond_graph(lattice, x, Z)
    return before == edge_set(g["i"], g["j"], g["n"]), x


def relax_job(job, calc):
    """Relax one structure {"key", "lattice", "Z", "frac", "ei", "ej", "en"} and test its bond graph."""
    from ase import Atoms

    Z = np.asarray(job["Z"], dtype=int)
    atoms = Atoms(numbers=Z, scaled_positions=job["frac"], cell=job["lattice"], pbc=True)
    rec = {"key": job["key"], "N": len(Z)}
    try:
        r, info = relax(atoms, calc)
        rec.update(info)
        L = np.array(r.get_cell())
        kept, x = graph_kept(L, r.get_scaled_positions(wrap=False), Z, job["ei"], job["ej"], job["en"])
        rec.update(graph_kept=bool(kept), relaxed_lattice=L, Z=Z, relaxed_frac=x)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return rec
