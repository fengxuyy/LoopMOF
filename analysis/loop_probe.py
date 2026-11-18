"""What the loops change within one network evaluation (Table S4), and the learned damping of the loops.

    python analysis/loop_probe.py probe OUT.csv [--model MODEL] [--ids IDS] [--sigmas 0.5,0.7,1.0,1.5,2.0]
    python analysis/loop_probe.py damping OUT.csv [--model MODEL] [--ids IDS]

probe: held-out QMOF structures (IDS: QMOF ids, one per line, batched 16 at a time in the order given; by default the
256 validation structures of up to 150 atoms of the paper, sorted by size) are noised to each level sigma as in
training. Positions get mean-free Gaussian noise of sigma per Cartesian axis, and each bond bit is kept with
probability exp(-(sigma / sigma_e)^2) and otherwise redrawn at the data's bond density. Atoms of one element are matched
to the true sites by optimal transport, so every estimate is compared with the nearest consistent truth. The network
runs on each noised structure once with four loops and once with one loop, both without self-conditioning, under
bfloat16 autocast on a GPU. The noise of each batch and level is drawn from its own seed (--seed, the batch and the
position of the level in --sigmas).

OUT.csv has one row per structure, noise level and readout: loop 1 to loop 4 (the estimate after each loop of the
four-loop evaluation), output (its output) and one-loop output (the output of the one-loop evaluation). Columns:
  qmof_id, n_atoms, sigma, readout
  true_bonds, wrong_bonds              bonds of the true graph, and missing plus spurious bonds of the estimate (p > 0.5)
  true_C, missing_C, spurious_C        the same for each bond class C: M-L (a metal with a non-metal heavy atom),
                                       organic (two non-metal heavy atoms), X-H (hydrogen with a non-metal), M-H, M-M
  valence_violations                   atoms with a valence violation in the estimate's bond graph (the rule of
                                       analysis/bond_changes.py) among valence_checked_atoms H, C, N and O atoms;
                                       valence_violations_true counts them in the true graph
  position_error_A                     RMS distance of the estimated positions from the true ones
  position_error_heavy_A               the same over atoms other than hydrogen

damping: the damping lambda(sigma) of the loops for the cells of the structures (by default the 256 cells of the paper)
at noise levels from 0.03 to 5 A; one row per structure and level.
MODEL defaults to the final stage-2 model, models/loopmof-finetuned/stage2.pt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
RELEASE = CODE.parent
MODEL = RELEASE / "models" / "loopmof-finetuned" / "stage2.pt"
IDS = RELEASE / "data" / "experiments" / "analyses" / "loop-probe" / "probe_qmof_ids.txt"
DAMPING_IDS = RELEASE / "data" / "experiments" / "analyses" / "loop-probe" / "damping_qmof_ids.txt"
NONMETAL = (1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86)
CLASSES = ("M-L", "organic", "X-H", "M-H", "M-M")
READOUTS = ("loop 1", "loop 2", "loop 3", "loop 4", "output", "one-loop output")
DAMPING_SIGMAS = (0.03, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)


def records(ids):
    """QMOF ids -> (Z, fractional coordinates, lattice, bonded pairs) from data/qmof-split."""
    from loopmof.data import load_bonds, structures
    from loopmof.geometry import lattice_matrix

    S = structures()
    return [(np.asarray(S[q]["Z"], np.int64), np.asarray(S[q]["frac"], float),
             lattice_matrix(np.asarray(S[q]["params"], float)), np.asarray(b).reshape(-1, 2))
            for q, b in zip(ids, load_bonds(ids))]


def pair_classes(Z, pad):
    """(B, N) atomic numbers -> (B, N, N) index into CLASSES, -1 for padding."""
    import torch

    nm = torch.zeros(119, dtype=torch.bool, device=Z.device)
    nm[list(NONMETAL)] = True
    isH = Z == 1
    isM = ~nm[Z.clamp(0, 118)] & ~pad
    isX = nm[Z.clamp(0, 118)] & ~isH & ~pad
    hi, hj, mi, mj, xi, xj = isH[:, :, None], isH[:, None], isM[:, :, None], isM[:, None], isX[:, :, None], isX[:, None]
    C = torch.full(Z.shape + (Z.shape[1],), -1, dtype=torch.long, device=Z.device)
    C[(mi & xj) | (xi & mj)] = 0
    C[xi & xj] = 1
    C[(hi & xj) | (xi & hj) | (hi & hj)] = 2
    C[(hi & mj) | (mi & hj)] = 3
    C[mi & mj] = 4
    return C


def valence(bits, Z, pad, metals):
    """Atoms with a valence violation in a bond graph (B, N, N), and the number of H, C, N and O atoms checked."""
    import torch

    m = ~pad
    pm = m[:, :, None] & m[:, None] & ~torch.eye(m.shape[1], dtype=torch.bool, device=m.device)[None]
    met = metals[Z] & m
    H, C, N, O = ((Z == z) & m for z in (1, 6, 7, 8))
    A = bits & pm
    A = A | A.transpose(1, 2)
    deg = A.sum(2)
    nm = (A & ~met[:, None, :]).sum(2)
    v = (H & (deg != 1)) | (C & ((deg < 2) | (deg > 4))) | (N & ((deg == 0) | (deg > 4))) | (O & ((nm > 2) | (deg == 0)))
    return v.sum(1), (H | C | N | O).sum(1)


def rms(dv, m):
    """(B, N, 3) A, (B, N) mask -> (B,) RMS length over the masked atoms."""
    return ((dv.norm(dim=-1) ** 2 * m).sum(1) / m.sum(1).clamp(min=1)).sqrt()


def readout_stats(bl, y, xtrue, Etrue, Z, L, pad, C, metals):
    """One readout (bond logits bl, positions y) against the truth -> {column: (B,) array}."""
    from loopmof.geometry import min_image

    m = ~pad
    pm = (m[:, :, None] & m[:, None]).triu(1)
    bits, Et = bl > 0, Etrue.bool()
    s = {"true_bonds": (Et & pm).sum((1, 2)), "wrong_bonds": ((bits != Et) & pm).sum((1, 2))}
    for ci, name in enumerate(CLASSES):
        mk = pm & (C == ci)
        s[f"true_{name}"] = (Et & mk).sum((1, 2))
        s[f"missing_{name}"] = (~bits & Et & mk).sum((1, 2))
        s[f"spurious_{name}"] = (bits & ~Et & mk).sum((1, 2))
    s["valence_violations"], s["valence_checked_atoms"] = valence(bits, Z, pad, metals)
    s["valence_violations_true"] = valence(Et, Z, pad, metals)[0]
    s["position_error_A"] = rms(min_image(y - xtrue, L), m)
    s["position_error_heavy_A"] = rms(min_image(y - xtrue, L), m & (Z != 1))
    return {k: v.cpu().numpy() for k, v in s.items()}


def probe(net, recs, names, sigmas, seed=145, batch=16):
    import torch
    from loopmof.bonds import METALS
    from loopmof.stage2 import _permute_pairs, add_noise, bond_density, bond_keep, noise_bonds, reassign_targets

    dev = next(net.parameters()).device
    metals = torch.as_tensor(np.asarray(METALS), device=dev)
    rows = []
    for s0 in range(0, len(recs), batch):
        rb = recs[s0:s0 + batch]
        B, N = len(rb), max(len(r[0]) for r in rb)
        Z, X = np.zeros((B, N), np.int64), np.zeros((B, N, 3), np.float32)
        L, pad, E = np.zeros((B, 3, 3), np.float32), np.ones((B, N), bool), np.zeros((B, N, N), np.float32)
        for b, (z, x, lat, p) in enumerate(rb):
            k = len(z)
            Z[b, :k], X[b, :k], L[b], pad[b, :k] = z, np.mod(x, 1.0), lat, False
            E[b, p[:, 0], p[:, 1]] = E[b, p[:, 1], p[:, 0]] = 1
        Zt, Xt, Lt, pt, Et = (torch.from_numpy(a).to(dev) for a in (Z, X, L, pad, E))
        C = pair_classes(Zt, pt)
        for k, sg in enumerate(sigmas):
            gen = torch.Generator(device=dev).manual_seed(seed * 100000 + s0 * 10 + k)
            sig = torch.full((B,), sg, device=dev)
            xt = add_noise(Xt, Lt, pt, sig, gen)
            xtrue, perm = reassign_targets(Xt, xt, Zt, Lt, pt, return_perm=True)
            Ep = _permute_pairs(Et, perm)
            et = noise_bonds(Ep, bond_keep(net.c, sig), bond_density(net.c, pt), pt, gen)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o4 = net(Zt, xt, Lt, pt, sig, loops=4, et=et)
                o1 = net(Zt, xt, Lt, pt, sig, loops=1, et=et)
            outs = list(zip(o4["aux_bond"], o4["aux_y"])) + [(o4["bond"], o4["y"]), (o1["bond"], o1["y"])]
            with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
                for name, (bl, y) in zip(READOUTS, outs):
                    st = readout_stats(bl.float(), y.float(), xtrue, Ep, Zt, Lt.float(), pt, C, metals)
                    for b in range(B):
                        rows.append({"qmof_id": names[s0 + b], "n_atoms": int((~pad[b]).sum()), "sigma": sg,
                                     "readout": name, **{c: v[b].item() for c, v in st.items()}})
        print(f"{s0 + B} / {len(recs)} structures", flush=True)
    return pd.DataFrame(rows)


def damping(net, recs, names):
    import torch

    L = torch.tensor(np.stack([r[2] for r in recs]), dtype=torch.float32)
    rows = []
    with torch.no_grad():
        for sg in DAMPING_SIGMAS:
            lam = net.damping(torch.full((len(recs),), sg), L).numpy()
            rows += [{"qmof_id": q, "sigma": sg, "damping": float(v)} for q, v in zip(names, lam)]
    return pd.DataFrame(rows)


def main():
    import torch
    from loopmof.stage2 import load_stage2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("probe", "damping"))
    ap.add_argument("out")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--ids", default="")
    ap.add_argument("--sigmas", default="0.5,0.7,1.0,1.5,2.0")
    ap.add_argument("--seed", type=int, default=145)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ids = open(a.ids or (IDS if a.mode == "probe" else DAMPING_IDS)).read().split()
    recs = records(ids)
    if a.mode == "probe":
        net, _ = load_stage2(a.model, a.device)
        D = probe(net, recs, ids, [float(s) for s in a.sigmas.split(",")], a.seed, a.batch)
    else:
        net, _ = load_stage2(a.model, "cpu")
        D = damping(net, recs, ids)
    D.to_csv(a.out, index=False)
    print(f"{len(D)} rows -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
