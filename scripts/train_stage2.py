r"""Train stage 2 from scratch, or fine-tune it on stability and repair pairs.

Base model (LoopMOF-base), eight GPUs:
    torchrun --nproc_per_node 8 scripts/train_stage2.py --out runs/base
Stability fine-tune:
    torchrun --nproc_per_node 8 scripts/train_stage2.py --out runs/stability --init runs/base/last.pt \
        --pairs ../data/fine-tuning-data/stability_pairs.pkl --equilibrium_floor 0.3 --reassign \
        --steps_total 4000 --lr 1e-4 --warmup 200 --eval_every 30
Chemistry fine-tune (stability pairs plus repair pairs in their noise band):
    torchrun --nproc_per_node 8 scripts/train_stage2.py --out runs/chemistry --init runs/stability/last.pt \
        --pairs ../data/fine-tuning-data/stability_pairs.pkl,../data/fine-tuning-data/repair_pairs.pkl \
        --pair_bands ,0.7:1.3 --equilibrium_floor 0.3 --reassign --steps_total 6000 --lr 1e-4 --warmup 200 \
        --eval_every 30

The global batch is bs x GPUs x accum structures (16 x 8 x 2 = 256 in the paper). A run stopped by --max_hours or
--stop_epoch resumes from its last.pt on the same schedule when started again with the same arguments.
"""
import argparse
import contextlib
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopmof.data import (StructureDataset, collate, cosine_lr, cut_batches, load_bonds, load_split,  # noqa: E402
                          split_ids)
from loopmof.stage2 import Stage2Config, Stage2Net, config_dict, stage2_loss  # noqa: E402

VAL_SIGMAS = (0.1, 0.3, 1.0, 3.0)
VAL_BS = 32


def save_checkpoint(ck, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(ck, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_pairs(files, bands, holdout=10):
    """Fine-tuning pairs of the given files; a file's noise band ("lo:hi" in A, or empty) is attached to its pairs.
    Pairs whose key is a multiple of `holdout` are held out."""
    files = files.split(",")
    bands = bands.split(",") if bands else [""] * len(files)
    assert len(bands) == len(files), "--pair_bands: one entry (lo:hi or empty) per --pairs file"
    pairs = []
    for f, b in zip(files, bands):
        rows = pickle.load(open(f, "rb"))
        if b:
            lo, hi = (float(v) for v in b.split(":"))
            rows = [{**r, "band": (lo, hi)} for r in rows]
        pairs += rows
    return [p for p in pairs if p["key"] % holdout != 0]


def evaluate(model, dsv, dev, reassign, rank, world):
    """Validation loss at fixed noise levels (self-conditioned, all loops), split over the ranks."""
    out = {}
    nb = (len(dsv) + VAL_BS - 1) // VAL_BS
    for s in VAL_SIGMAS:
        sse, n, hit, errs, bt = 0.0, 0, 0, [], [0.0, 0.0, 0.0]
        for b in range(rank, nb, world):
            i = b * VAL_BS
            g = torch.Generator(device=dev).manual_seed(1234 + b)
            batch = {k: v.to(dev) for k, v in collate([dsv[j] for j in range(i, min(i + VAL_BS, len(dsv)))]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, st = stage2_loss(model, batch, gen=g, sigma_fixed=s, use_sc=True, reassign=reassign)
            sse, n, hit = sse + st["sse"], n + st["n"], hit + st["hit"]
            errs.append(st["err"])
            bt = [bt[0] + st["btp"], bt[1] + st["bfp"], bt[2] + st["bfn"]]
        if world > 1:
            acc = torch.tensor([sse, n, hit, *bt], device=dev, dtype=torch.float64)
            dist.all_reduce(acc)
            sse, n, hit, bt = float(acc[0]), float(acc[1]), float(acc[2]), acc[3:6].tolist()
            parts = [None] * world
            dist.all_gather_object(parts, np.concatenate(errs) if errs else np.zeros(0))
            errs = parts
        e = np.concatenate(errs)
        out[str(s)] = {
            "pos_loss": sse / n,
            "hit": hit / n,
            "err_med": float(np.median(e)),
            "err_rms": float(np.sqrt((e**2).mean())),
            "err_lt0.3": float((e < 0.3).mean()),
            "bond_f1": 2 * bt[0] / max(2 * bt[0] + bt[1] + bt[2], 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--bs", type=int, default=16, help="structures per GPU and micro-batch")
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per optimizer step")
    ap.add_argument("--budget", type=int, default=360000, help="at most this many atom pairs, B x (max N)^2, per "
                    "micro-batch; a smaller batch's loss is scaled by B / bs (0 = off)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=1280)
    ap.add_argument("--heads", type=int, default=20)
    ap.add_argument("--n_head", type=int, default=1)
    ap.add_argument("--n_mid", type=int, default=4)
    ap.add_argument("--n_tail", type=int, default=1)
    ap.add_argument("--loops", type=int, default=4, help="each step draws its loop count from 1 to this")
    ap.add_argument("--d_z", type=int, default=384, help="pair width")
    ap.add_argument("--nmax", type=int, default=500)
    ap.add_argument("--val_n", type=int, default=400, help="validation structures")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=10, help="epochs between validations and checkpoints")
    ap.add_argument("--max_hours", type=float, default=float("inf"),
                    help="stop cleanly at the end of the first epoch that ends after this many hours (resumable)")
    ap.add_argument("--stop_epoch", type=int, default=-1, help="stop after this epoch (resumable); -1 = off")
    ap.add_argument("--init", default="", help="fine-tuning: start from this checkpoint's weights")
    ap.add_argument("--pairs", default="", help="fine-tuning: comma-separated pickles of pairs")
    ap.add_argument("--pair_bands", default="", help="noise band lo:hi (A) per --pairs file, empty = none")
    ap.add_argument("--equilibrium_floor", type=float, default=0.0, help="a pair drawing sigma below this (A) is "
                    "noised from its target")
    ap.add_argument("--reassign", action="store_true", help="optimal-transport reassignment of the targets")
    ap.add_argument("--steps_total", type=int, default=0, help="> 0: set the epochs to about this many steps")
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(args.seed + rank)
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        json.dump(vars(args), open(out / "args.json", "w"), indent=1)

    tr = load_split("train", args.nmax)
    va = load_split("val", args.nmax)[: args.val_n]
    btr = load_bonds(split_ids("train", args.nmax))
    bva = load_bonds(split_ids("val", args.nmax))[: len(va)]
    lens = np.array([len(r[0]) for r in tr])
    pairs = load_pairs(args.pairs, args.pair_bands) if args.pairs else []
    if pairs:
        lens = np.concatenate([lens, [len(p["Z"]) for p in pairs]])
        if rank == 0:
            print(f"{len(pairs)} fine-tuning pairs after {len(tr)} training structures", flush=True)
    ds = StructureDataset(tr, btr, True, args.seed, pairs)
    dsv = StructureDataset(va, bva, False)

    config = Stage2Config(d=args.d, heads=args.heads, n_head=args.n_head, n_mid=args.n_mid, n_tail=args.n_tail,
                          loops=args.loops, d_z=args.d_z)
    model = Stage2Net(config).to(dev)
    model.checkpoint_loops = True
    step, epoch0, best, ck_resume = 0, 0, 1e9, None
    if (out / "last.pt").exists():
        ck_resume = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck_resume["model"])
        step, epoch0, best = ck_resume["step"], ck_resume["epoch"] + 1, ck_resume["best"]
        if rank == 0:
            print(f"resumed from epoch {ck_resume['epoch']} step {step}", flush=True)
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
        if rank == 0:
            print(f"initialised from {args.init}", flush=True)
    params = dict(model.named_parameters())
    no_decay = [p for n, p in params.items() if p.dim() < 2 or n.startswith("z.")]
    decay = [p for n, p in params.items() if not (p.dim() < 2 or n.startswith("z."))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    if ck_resume is not None:
        opt.load_state_dict(ck_resume["opt"])
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True) if ddp \
        else model

    def epoch_batches(epoch):
        """Batches of similar size: chunks of 50 batches' worth of a random permutation, sorted by size and cut."""
        rng = np.random.default_rng([args.seed, epoch])
        perm = rng.permutation(len(ds))
        batches = []
        for i in range(0, len(perm), args.bs * 50):
            ch = perm[i : i + args.bs * 50]
            batches += cut_batches(ch[np.argsort(lens[ch])], lens, args.bs, args.budget)
        return rng, batches

    steps_per_epoch = len(ds) // (args.bs * world * args.accum)
    if args.budget:
        steps_per_epoch = len(epoch_batches(epoch0)[1]) // world // args.accum
    if args.steps_total:
        args.epochs = max(1, int(round(args.steps_total / steps_per_epoch)))
        if rank == 0:
            json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    total = steps_per_epoch * args.epochs
    if rank == 0:
        print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M train {len(ds)} val {len(dsv)} "
              f"steps/epoch {steps_per_epoch} total {total}", flush=True)

    def checkpoint(epoch):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "config": config_dict(config),
                "args": vars(args), "epoch": epoch, "step": step, "best": best}

    log = open(out / "log.jsonl", "a") if rank == 0 else None
    t_start = time.time()
    if 0 <= args.stop_epoch < epoch0:
        if ddp:
            dist.destroy_process_group()
        return
    for epoch in range(epoch0, args.epochs):
        ds.epoch = epoch
        rng, batches = epoch_batches(epoch)
        batches = [batches[i] for i in rng.permutation(len(batches))]
        nb = len(batches) // world
        dl = torch.utils.data.DataLoader(ds, batch_sampler=batches[rank * nb : (rank + 1) * nb], collate_fn=collate,
                                         num_workers=args.workers, pin_memory=True)
        model.train()
        agg, t0, skipped = [0.0, 0], time.time(), 0
        it = iter(dl)
        while True:
            micro = list(itertools.islice(it, args.accum))
            if len(micro) < args.accum:
                break
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, args.warmup, args.lr)
            r = np.random.default_rng([args.seed, step, 7])
            loops = int(r.integers(1, args.loops + 1))
            use_sc = bool(r.random() < 0.5)
            opt.zero_grad(set_to_none=True)
            lsum = 0.0
            for mi, batch in enumerate(micro):
                batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
                sync = contextlib.nullcontext() if not ddp or mi == args.accum - 1 else net.no_sync()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = stage2_loss(net, batch, loops=loops, use_sc=use_sc, reassign=args.reassign,
                                              self_floor=args.equilibrium_floor)
                    w = batch["Z"].shape[0] / args.bs if args.budget else 1.0
                    (loss * w / args.accum).backward()
                lsum += float(loss)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
            step += 1
            agg[0] += lsum / args.accum
            agg[1] += 1
        t_train = time.time() - t0
        do_eval = epoch % args.eval_every == 0 or epoch == args.epochs - 1
        if do_eval:
            t1 = time.time()
            model.eval()
            with torch.no_grad():
                ev = evaluate(model, dsv, dev, args.reassign, rank, world)
            t_val = time.time() - t1
        if rank == 0 and do_eval:
            rec = {"epoch": epoch, "step": step, "time_h": (time.time() - t_start) / 3600, "skipped": skipped,
                   "train_loss": agg[0] / max(agg[1], 1), "t_train_min": t_train / 60, "t_val_min": t_val / 60,
                   "world": world, "val": ev}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"== epoch {epoch} train {rec['train_loss']:.3f} | " + " ".join(
                f"s{k} loss {v['pos_loss']:.3f} hit {v['hit']:.2f} rms {v['err_rms']:.3f} bf1 {v['bond_f1']:.2f}"
                for k, v in ev.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
            vl = float(np.mean([v["pos_loss"] for v in ev.values()]))
            best_now = vl < best
            best = min(best, vl)
            save_checkpoint(checkpoint(epoch), out / "last.pt")
            if best_now:
                save_checkpoint(checkpoint(epoch), out / "best.pt")
        stop = torch.tensor(float((time.time() - t_start) / 3600 > args.max_hours or epoch == args.stop_epoch),
                            device=dev)
        if ddp:
            dist.broadcast(stop, 0)
            dist.barrier()
        if bool(stop):
            if rank == 0 and not do_eval:
                save_checkpoint(checkpoint(epoch), out / "last.pt")
            if rank == 0:
                print(f"stopped after epoch {epoch} step {step}; checkpoint saved", flush=True)
            if ddp:
                dist.barrier()
            break
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
