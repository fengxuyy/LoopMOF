r"""Fine-tune stage 1 for realisability by reward-weighted maximum likelihood.

Every epoch trains on the QMOF training sequences plus `per_epoch` proposals drawn with replacement with probability
proportional to k / n, the share of the n structures built from the proposal that pass the chemistry check (rows
{"key", "tokens", "k", "n"} of --data, as written by scripts/build_finetune_data.py realisability).

    python scripts/finetune_stage1.py --init ../models/loopmof-base/stage1.pt \
        --data ../data/fine-tuning-data/realisability_proposals.pkl --out runs/stage1-realisability --device cpu
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.stage1 import batchify, config_dict, evaluate, load_stage1, load_tokens, stage1_loss  # noqa: E402


def finetune(model, tr, va, own, args, dev, out):
    """AdamW with a one-cycle schedule; every epoch the training sequences plus args.per_epoch proposals drawn with
    probability proportional to k / n. Saves the last epoch as last.pt."""
    w = np.asarray([r["k"] / r["n"] for r in own], float)
    p = w / w.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    per = (len(tr) + args.per_epoch) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * per, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    log = open(out / "log.jsonl", "w")
    ev = evaluate(model, va, dev)
    log.write(json.dumps({"epoch": -1, **ev}) + "\n")
    print(f"train {len(tr)} + {args.per_epoch} of {len(own)} proposals per epoch; validation loss before "
          f"{ev['nll']:.3f}", flush=True)
    for ep in range(args.epochs):
        t0, tl = time.time(), []
        pick = rng.choice(len(own), args.per_epoch, replace=True, p=p)
        seqs = tr + [own[i]["tokens"] for i in pick]
        order = rng.permutation(len(seqs))
        model.train()
        for i in range(0, per * args.bs, args.bs):
            x = batchify([seqs[j] for j in order[i : i + args.bs]]).to(dev)
            loss, _ = stage1_loss(model, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(float(loss))
        ev = evaluate(model, va, dev)
        rec = {"epoch": ep, "train_loss": float(np.mean(tl)), **ev, "min": (time.time() - t0) / 60}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    torch.save({"config": config_dict(model.c), "model": model.state_dict(), "epoch": args.epochs - 1, "val": ev},
               out / "last.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="stage-1 model file to start from")
    ap.add_argument("--data", required=True, help="proposals with their check outcomes (pickle)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--per_epoch", type=int, default=4000, help="proposals added to every epoch")
    ap.add_argument("--seed", type=int, default=132)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    model, _ = load_stage1(args.init, dev)
    tr, va = load_tokens("train"), load_tokens("val")
    finetune(model, tr, va, pickle.load(open(args.data, "rb")), args, dev, out)


if __name__ == "__main__":
    main()
