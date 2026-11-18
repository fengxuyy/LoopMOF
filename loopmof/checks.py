"""The 15 MOFChecker checks of validity (MOFChecker 0.9.6, as ADiT and Mofasa report them).

A structure is valid if it has a metal, carbon and hydrogen, none of the eleven defects below and no EQeq partial charge
above 3e in magnitude. A check that cannot be completed counts as failed. VALID6 are the six checks that the training
data use (lone molecule, under-coordinated C and N, over-coordinated C, atomic overlap, exposed metal).

MOFChecker imports a Fortran extension that fails in a process that has imported torch first, so these checks run in
their own processes (scripts/check.py).
"""
import time
import warnings

VALID6 = ["has_lone_molecule", "has_undercoordinated_c", "has_undercoordinated_n", "has_overcoordinated_c",
          "has_atomic_overlaps", "has_geometrically_exposed_metal"]
DEFECTS = VALID6 + ["has_overcoordinated_n", "has_overcoordinated_h", "has_undercoordinated_rare_earth",
                    "has_undercoordinated_alkali_alkaline", "has_suspicicious_terminal_oxo", "has_high_charges"]
PRESENCE = ["has_metal", "has_carbon", "has_hydrogen"]
HASHES = ["graph_hash", "undecorated_scaffold_hash"]


def high_charges(structure):
    """MOFChecker's charge check (EQeq charges of the structure's CIF, any |q| > 3)."""
    from tempfile import NamedTemporaryFile

    import numpy as np
    from pyeqeq.main import run_on_cif
    from pymatgen.io.cif import CifWriter

    with NamedTemporaryFile("w", suffix=".cif") as f:
        f.write(str(CifWriter(structure)))
        f.flush()
        charges = run_on_cif(f.name, verbose=False)
    return bool(np.sum(np.abs(charges) > 3))


def check_structure(lattice, Z, frac, hashes=True):
    """All checks of one structure: True / False per check (None if it raised), valid (15 checks), valid6 and the
    MOFChecker graph hashes."""
    from mofchecker import MOFChecker
    from pymatgen.core import Lattice, Structure

    out = {}
    t0 = time.time()
    st = Structure(Lattice(lattice), [int(z) for z in Z], frac)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mc = MOFChecker(st)
        except Exception as e:  # noqa: BLE001
            out["error"] = f"init: {type(e).__name__}: {e}"[:200]
            out["valid"] = out["valid6"] = False
            return out
        for name in DEFECTS + PRESENCE + (HASHES if hashes else []):
            try:
                if name == "has_high_charges":
                    v = high_charges(mc.structure)
                else:
                    v = getattr(mc, name)
                out[name] = bool(v) if name.startswith("has_") else v
            except Exception as e:  # noqa: BLE001
                out[name] = None
                out.setdefault("error", f"{name}: {type(e).__name__}: {e}"[:200])
    out["seconds"] = time.time() - t0
    out["valid6"] = all(out.get(k) is False for k in VALID6)
    out["valid"] = all(out.get(k) is False for k in DEFECTS) and all(out.get(k) is True for k in PRESENCE)
    return out
