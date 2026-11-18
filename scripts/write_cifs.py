"""Write the structures of a run as CIF files.

    python scripts/write_cifs.py RUN [--stage as_generated|relaxed|both]

Reads RUN/samples.pkl (the structures as generated) and RUN/relax/relax_*.pkl (after relaxation) and writes
RUN/cif/as_generated/<key>.cif and RUN/cif/relaxed/<key>.cif in space group P1, the layout of the released
structures.tar.gz files. A structure whose relaxation failed has no relaxed file.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


def write_cif(path, lattice, Z, frac):
    atoms = Atoms(numbers=np.asarray(Z, int), cell=np.asarray(lattice, float),
                  scaled_positions=np.asarray(frac, float), pbc=True)
    write(path, atoms, format="cif")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder (samples.pkl, relax/)")
    ap.add_argument("--stage", choices=("as_generated", "relaxed", "both"), default="both")
    args = ap.parse_args()
    run = Path(args.run)
    written = {}
    if args.stage in ("as_generated", "both"):
        out = run / "cif" / "as_generated"
        out.mkdir(parents=True, exist_ok=True)
        recs = pickle.load(open(run / "samples.pkl", "rb"))
        for r in recs:
            write_cif(out / f"{r['key']}.cif", r["dec"]["lattice"], r["dec"]["Z"], r["dec"]["frac"])
        written["as generated"] = len(recs)
    if args.stage in ("relaxed", "both"):
        out = run / "cif" / "relaxed"
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted((run / "relax").glob("relax_*.pkl")):
            for r in pickle.load(open(f, "rb")):
                if "relaxed_frac" in r:
                    write_cif(out / f"{r['key']}.cif", r["relaxed_lattice"], r["Z"], r["relaxed_frac"])
                    n += 1
        written["relaxed"] = n
    print(", ".join(f"{n} {stage}" for stage, n in written.items()), "->", run / "cif", flush=True)


if __name__ == "__main__":
    main()
