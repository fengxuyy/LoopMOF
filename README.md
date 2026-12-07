<p align="center"><img src="docs/cover.png" alt="LoopMOF" width="100%"></p>

LoopMOF generates metal–organic frameworks with all of their atoms, hydrogens included, in two stages. Stage 1 is a
small causal transformer that writes the composition and the unit cell as a sequence of tokens. Stage 2 is a looped
diffusion model that places the atoms in that cell together with an explicit bond graph; its looped blocks share their
weights and run several times within each network call, each loop starting from the positions and bonds that the
previous loop produced.

This repository holds the model, its training, sampling, relaxation and evaluation, and the analyses of the [paper](https://arxiv.org/abs/2612.06822).
The commands that reproduce the paper and the code that recomputes its tables and figures are part of the supplementary
data.

## Installation

```bash
git clone https://github.com/fengxuyy/LoopMOF.git
cd LoopMOF
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper (Python 3.11, torch 2.6.0). The models were trained and
sampled on AMD MI250X GPUs with the ROCm build of torch; the CUDA build runs the same code. Stage-1 sampling, the
checks and the analyses run on CPU.

## Models and data

| Resource | Location |
|---|---|
| Paper | [arXiv](https://arxiv.org/abs/2612.06822) |
| Supplementary data (all models and data below, and a copy of this code) | [Zenodo](https://doi.org/10.5281/zenodo.24802722) |
| LoopMOF-base and LoopMOF-finetuned model files | [Hugging Face](https://huggingface.co/fengxuyy/LoopMOF) |
| The LoopMOF database, searchable in the browser | [loopmof.com](https://loopmof.com) |

The trained models, the training data, the LoopMOF database and the data of every experiment are released with the
paper as its supplementary data:

| Folder | Contents |
|---|---|
| `models/` | LoopMOF-base and LoopMOF-finetuned (stage 1 and stage 2 each), the stability stage of the fine-tuning and the models of the hyperparameter selections |
| `data/qmof-split/` | The QMOF structures and bond graphs the models were trained on, and the training, validation and test split |
| `data/fine-tuning-data/` | The training data of the three fine-tunes |
| `data/loopmof-database/` | The LoopMOF database of generated structures (CSV, CIF and SQLite) |
| `data/experiments/` | The inputs, per-sample outcomes and structures of every experiment, and the data of the analyses |

The scripts look for the models in `../models` and the data in `../data`, so place the repository next to these two
folders (the `code/` folder of the supplementary data is a copy of this repository):

```
supplementary_data/
├── models/
├── data/
└── LoopMOF/        this repository
```

The environment variable `LOOPMOF_DATA` points the training scripts to another copy of `data/qmof-split`.

## Generating structures

```bash
# compositions and cells from stage 1 (CPU)
python scripts/sample_stage1.py ../models/loopmof-finetuned/stage1.pt runs/demo --n 100 --seed 0 --device cpu
# atoms and bonds from stage 2 with the paper's sampler (one GPU)
python scripts/sample_stage2.py ../models/loopmof-finetuned/stage2.pt runs/demo --ref runs/demo/samples.pkl --generate
# CIF files of the generated structures
python scripts/write_cifs.py runs/demo/gen --stage as_generated
```

`runs/demo/gen/samples.pkl` holds one record per structure with its cell, elements, fractional coordinates and
declared bond graph. `sample_stage2.py` defaults to the paper's sampler, four loops and 920 network calls per
structure with four band restarts and twelve window restarts. With `--shard I/M` it builds records I, I + M, ..., so
that shards can run in parallel on separate GPUs, and `scripts/merge_shards.py` joins them.

## Evaluation

```bash
python scripts/relax.py runs/demo/gen          # relaxation with Orb-v3 + D3(BJ) and the graph-kept test (GPU)
python scripts/check.py runs/demo/gen          # the 15 MOFChecker checks, as generated and after relaxation (CPU)
python scripts/chemistry.py runs/demo/gen      # the chemistry check of plausibility (CPU)
python scripts/evaluate.py runs/demo/gen       # outcomes.csv, one row per structure
python scripts/write_cifs.py runs/demo/gen     # CIF files as generated and after relaxation
```

A structure is *valid* when it passes the 15 MOFChecker checks and *strictly valid* when it is valid after relaxation
and keeps its bond graph through the relaxation. It is *plausible* when it is valid after relaxation and passes the
chemistry check, which asks for closed-shell Lewis structures of its molecules, charges that balance the metals in
common oxidation states and synthetically accessible linkers.

## Training

```bash
python scripts/train_stage1.py --out runs/stage1 --device cpu              # stage 1 (CPU)
torchrun --nproc_per_node 8 scripts/train_stage2.py --out runs/stage2      # stage 2 (eight GPUs)
```

The default settings are those of LoopMOF-base. LoopMOF-finetuned adds a stability fine-tune and a chemistry fine-tune
of stage 2 and a realisability fine-tune of stage 1, each on data built from the samples of the previous model.
`scripts/build_finetune_data.py` builds these data; the supplementary data give the command of every released model
and of its fine-tuning data (`reproduce/models.sh`, `reproduce/fine_tuning_data.sh`).

## Reproducing the paper

The supplementary data hold everything that reproduces the paper with this code: `reproduce/` lists every command
behind the released models, experiments, database and analyses, with the seeds, shard counts and sampler settings of
the paper; `tables/` recomputes the numbers of the paper's tables from the released data, and `figures/` redraws the
figures of the paper and the SI.

## Repository layout

| Path | Contents |
|---|---|
| `loopmof/stage1.py` | Stage 1: the causal transformer over composition and cell tokens, its loss and sampling |
| `loopmof/stage2.py` | Stage 2: the looped diffusion network over positions and bonds, its loss and the sampler with band and window restarts |
| `loopmof/data.py` | The training data, datasets and batching |
| `loopmof/bonds.py`, `loopmof/geometry.py` | The bond rule (MOFChecker's tuned VESTA cutoffs) and periodic geometry |
| `loopmof/relax.py` | Relaxation with Orb-v3 or MACE-MP-0 plus D3(BJ), and the graph-kept test |
| `loopmof/checks.py` | The 15 MOFChecker checks |
| `loopmof/chemistry.py` | The chemistry check of plausibility |
| `scripts/` | Command-line steps: training and fine-tuning, sampling, relaxation, checks, outcomes, CIF export and the fine-tuning data |
| `analysis/` | The analyses of the paper: loop and fork probes, bond changes in relaxation, dimensionality, novelty, distributions, molecule census and the chemistry columns of the database |

Every script describes its inputs and outputs in its help (`python scripts/<name>.py --help`).

## License

The code is released under the MIT License ([LICENSE](LICENSE)).

## Citation

If you use LoopMOF, please cite [*LoopMOF: Looped Diffusion for All-Atom Generation of Metal–Organic
Frameworks*](https://arxiv.org/abs/2612.06822):

```bibtex
@misc{yang2026loopmof,
  title         = {{LoopMOF}: Looped Diffusion for All-Atom Generation of Metal--Organic Frameworks},
  author        = {Yang, Fengxu and Evans, Jack D.},
  year          = {2026},
  eprint        = {2612.06822},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.06822}
}
```
