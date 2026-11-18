"""Train stage 1 from scratch on the training split, keeping the epoch with the lowest validation loss (best.pt).

    python scripts/train_stage1.py --out runs/stage1 --device cpu
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.stage1 import (Stage1Config, Stage1Net, batchify, config_dict, evaluate, load_tokens,  # noqa: E402
                            stage1_loss)


def fit(model, tr, va, args, dev, out):
    """AdamW with a one-cycle schedule; early stopping after `patience` epochs without a better validation loss."""
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(tr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.03)
    rng = np.random.default_rng(args.seed)
    best, bad, log = 1e9, 0, open(out / "log.jsonl", "a")
    for ep in range(args.epochs):
        t0, tl = time.time(), []
        order = rng.permutation(len(tr))
        for i in range(0, len(order) - args.bs + 1, args.bs):
            x = batchify([tr[j] for j in order[i : i + args.bs]]).to(dev)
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
        if ev["nll"] < best:
            best, bad = ev["nll"], 0
            torch.save({"config": config_dict(model.c), "model": model.state_dict(), "epoch": ep, "val": ev},
                       out / "best.pt")
        else:
            bad += 1
        if bad >= args.patience:
            print(f"early stop at epoch {ep}; best validation loss {best:.3f}", flush=True)
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    tr, va = load_tokens("train"), load_tokens("val")
    model = Stage1Net(Stage1Config(d=args.d, heads=args.heads, layers=args.layers, dropout=args.dropout)).to(dev)
    print(f"train {len(tr)} val {len(va)} params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    fit(model, tr, va, args, dev, out)


if __name__ == "__main__":
    main()
