"""Train TinyVLA on the expert demonstrations.

    python scripts/train.py --tag discrete --head discrete        # the main model
    python scripts/train.py --tag base                            # continuous head, L1 loss
    python scripts/train.py --tag mse --loss mse                  # continuous head, squared error
    python scripts/train.py --tag disc_data1500 --head discrete --episodes 1500

Behaviour cloning: each sample is (front image, wrist image, arm state, instruction) at one
step, and the target is the expert's next ``chunk`` actions. On top of that, the pointing head
is trained to find the named object and its goal among the front-camera patches (weight
--ground-weight; turn it off with --no-ground), on the demonstration frames and on
--ground-batch single-frame scenes per step from scripts/generate_grounding.py (co-training;
0 turns it off). Random image shifts of up to 4 pixels are the only augmentation (colour is
what the instructions talk about, so no colour jitter). bf16 autocast, AdamW, linear warm-up
then cosine decay. The full training state is saved every --save-every steps, and --resume
continues from it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from tinyvla.data import Shard, shards  # noqa: E402
from tinyvla.model import GRID, WHERE_SCALE, WHERE_SHIFT, Config, TinyVLA, tokenize  # noqa: E402
from tinyvla.scene import front_pixel  # noqa: E402
from tinyvla.stream import (DemoStream, GroundingStream, grounding_targets, patch_labels,  # noqa: E402
                            random_shift, where_mask)

ROOT = Path(__file__).resolve().parents[1]


def load_val(path, chunk, every=3):
    """A fixed validation set: every third step of every validation episode, plus each episode's
    first frame with the object positions (to score grounding where the gripper gives no hint)."""
    cols = {k: [] for k in ("front", "wrist", "proprio", "tokens", "actions", "mask", "where", "where_mask", "patch")}
    first = {k: [] for k in ("front", "wrist", "proprio", "tokens", "objects", "pixels", "target", "goal", "has_goal")}
    for p in shards(path):
        sh = Shard(p)
        for i in range(len(sh)):
            ep = sh.episode(i)
            n = len(ep["actions"])
            tok = np.array(tokenize(ep["meta"]["instruction"]))
            where, first_close, has_goal = grounding_targets(ep["meta"], ep["actions"])
            patch = patch_labels(where)
            objs = np.full((8, 2), 9.0, np.float32)
            objs[:len(ep["meta"]["objects"])] = [o[1:3] for o in ep["meta"]["objects"]]
            pix = np.full((8, 2), 999.0, np.float32)
            pix[:len(ep["meta"]["objects"])] = [front_pixel((o[1], o[2], 0.02)) for o in ep["meta"]["objects"]]
            for k, v in (("front", ep["front"][0]), ("wrist", ep["wrist"][0]), ("proprio", ep["proprio"][0]),
                         ("tokens", tok), ("objects", objs), ("pixels", pix),
                         ("target", [o[0] for o in ep["meta"]["objects"]].index(ep["meta"]["target"])),
                         ("goal", where[2:] * WHERE_SCALE + np.array(WHERE_SHIFT, np.float32)), ("has_goal", has_goal)):
                first[k].append(v)
            for t in range(0, n, every):
                idx = np.arange(t, t + chunk)
                cols["front"].append(ep["front"][t]); cols["wrist"].append(ep["wrist"][t])
                cols["proprio"].append(ep["proprio"][t]); cols["tokens"].append(tok)
                cols["actions"].append(ep["actions"][np.minimum(idx, n - 1)])
                cols["mask"].append((idx < n).astype(np.float32))
                cols["where"].append(where); cols["where_mask"].append(where_mask(t, first_close, has_goal))
                cols["patch"].append(patch)
    val = {k: torch.from_numpy(np.stack(v)) for k, v in cols.items()}
    return val, {k: torch.from_numpy(np.stack(v)) for k, v in first.items()}


@torch.no_grad()
def first_frame_grounding(model, first, dev):
    """On each validation episode's first frame (gripper at home, so only the words say which
    object): does the pointer pick the patch nearest the named object, is the regressed target
    position nearest it, and is the regressed goal within 4 cm?"""
    model.eval()
    b = {k: v.to(dev) for k, v in first.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, aux = model(b["front"], b["wrist"], b["proprio"], b["tokens"], where=True)
    model.train()
    if aux is None:
        return {}
    cell = 96 // GRID
    p = aux["point"][:, 0].argmax(-1)
    centre = torch.stack([p % GRID, p // GRID], -1).float() * cell + cell / 2
    pointed = (b["pixels"] - centre[:, None]).norm(dim=-1).argmin(-1)
    xy = aux["xy"].float().view(-1, 2, 2) * WHERE_SCALE + torch.tensor(WHERE_SHIFT, device=dev)
    nearest = (b["objects"] - xy[:, :1]).norm(dim=-1).argmin(-1)
    goal_ok = ((xy[:, 1] - b["goal"]).norm(dim=-1) < 0.04)[b["has_goal"]]
    return {"first_frame_pointer_right": (pointed == b["target"]).float().mean().item(),
            "first_frame_target_right": (nearest == b["target"]).float().mean().item(),
            "first_frame_goal_within_4cm": goal_ok.float().mean().item()}


@torch.no_grad()
def validate(model, val, dev, batch=256):
    model.eval()
    loss = first = chunk = grip = 0.0
    hits, counts = np.zeros(2), np.zeros(2)
    turn = [0.0, 0.0, 0]          # wrist-turn frames: |predicted yaw| summed, right sign, count
    n = len(val["actions"])
    for s in range(0, n, batch):
        b = {k: v[s:s + batch].to(dev) for k, v in val.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, aux = model(b["front"], b["wrist"], b["proprio"], b["tokens"], where=True)
        out = out.float()
        m = len(b["actions"])
        if aux is not None:     # share of predictions within 3 cm, for the target and for the goal
            dist = (aux["xy"].float() - b["where"]).view(-1, 2, 2).norm(dim=-1) * WHERE_SCALE
            lab = b["where_mask"].view(-1, 2, 2)[..., 0]
            hits += ((dist < 0.03).float() * lab).sum(0).cpu().numpy()
            counts += lab.sum(0).cpu().numpy()
        loss += model.loss(out, b["actions"], b["mask"]).item() * m
        a = model.decode(out)
        err = (a - b["actions"]).abs()
        first += err[:, 0, :4].mean().item() * m
        chunk += ((err[..., :4].mean(-1) * b["mask"]).sum() / b["mask"].sum()).item() * m
        grip += (torch.sign(a[:, 0, 4]) != torch.sign(b["actions"][:, 0, 4])).float().mean().item() * m
        rot = b["actions"][:, 0, 3].abs() > 0.5       # the expert is turning the wrist
        turn[0] += a[rot, 0, 3].abs().sum().item()
        turn[1] += (torch.sign(a[rot, 0, 3]) == torch.sign(b["actions"][rot, 0, 3])).sum().item()
        turn[2] += int(rot.sum())
    model.train()
    res = {"loss": loss / n, "l1_first": first / n, "l1_chunk": chunk / n, "grip_error": grip / n,
           "turn_magnitude": turn[0] / max(1, turn[2]), "turn_sign_right": turn[1] / max(1, turn[2])}
    if counts.all():
        res["target_within_3cm"], res["goal_within_3cm"] = (hits / counts).tolist()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/train"))
    ap.add_argument("--val", default=str(ROOT / "data/val"))
    ap.add_argument("--episodes", type=int, default=None, help="use only the first N training episodes")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--head", default="continuous", choices=["continuous", "discrete"])
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--no-wrist", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-ground", action="store_true", help="no auxiliary grounding head (plain behaviour cloning)")
    ap.add_argument("--ground-weight", type=float, default=1.0)
    ap.add_argument("--ground-data", default=str(ROOT / "data/ground"))
    ap.add_argument("--ground-batch", type=int, default=32, help="grounding scenes per step (0: no co-training)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--vram", type=float, default=None, help="cap this process's share of GPU memory (0-1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", default="l1", choices=["l1", "mse"], help="continuous head only")
    ap.add_argument("--save-every", type=int, default=1000, help="steps between resume states")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<tag>.state.pt if it exists")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    if args.vram:
        torch.cuda.set_per_process_memory_fraction(args.vram)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cfg = Config(d=args.d, layers=args.layers, chunk=args.chunk, head=args.head, wrist=not args.no_wrist,
                 ground=not args.no_ground)
    model = TinyVLA(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "pos" not in n and "word" not in n
             and "queries" not in n and "kind" not in n and n != "where"]
    other = [p for n, p in model.named_parameters() if not any(p is q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    out_dir = ROOT / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    state_path = out_dir / f"{args.tag}.state.pt"
    log = {"args": vars(args), "config": model.config(), "params": n_params, "train": [], "val": []}
    start, elapsed = 0, 0.0
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start, elapsed, log = st["step"], st["elapsed"], st["log"]
        print(f"resuming {args.tag} from step {start}", flush=True)
    data_seed = args.seed + 1000 * start         # fresh samples after a resume
    stream = DemoStream(shards(args.data), args.chunk, args.episodes, seed=data_seed)
    loader = DataLoader(stream, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    cotrain = cfg.ground and args.ground_batch > 0
    if cotrain:
        ground = iter(DataLoader(GroundingStream(args.ground_data, seed=data_seed), batch_size=args.ground_batch,
                                 num_workers=1, pin_memory=True, persistent_workers=True, prefetch_factor=8))
    val, first = load_val(args.val, args.chunk)
    print(f"{args.tag}: {n_params / 1e6:.2f}M parameters, {len(stream.index)} episodes, "
          f"{len(val['actions'])} validation samples", flush=True)

    t0 = time.time() - elapsed
    t_start = time.time()
    run = run_where = 0.0
    for step, b in enumerate(loader, start=start + 1):
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        B = len(b["actions"])
        if cotrain:     # append the grounding scenes; they only enter the where loss
            g = {k: v.to(dev, non_blocking=True) for k, v in next(ground).items()}
            for k in ("front", "wrist", "proprio", "tokens", "where", "where_mask", "patch"):
                b[k] = torch.cat([b[k], g[k]])
        front, wrist = b["front"], b["wrist"]
        if not args.no_aug:
            front, wrist = random_shift(front), random_shift(wrist)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, aux = model(front, wrist, b["proprio"], b["tokens"], where=True)
        act_loss = model.loss(out[:B].float(), b["actions"], b["mask"], args.loss)
        loss = act_loss
        if aux is not None:
            wl = (model.where_loss(aux["xy"].float(), b["where"], b["where_mask"])
                  + model.point_loss(aux["point"], b["patch"], b["where_mask"]))
            run_where += wl.item() if step % 50 == 0 else 0.0
            loss = act_loss + args.ground_weight * wl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += act_loss.item() if step % 50 == 0 else 0.0
        if step % 500 == 0:
            log["train"].append({"step": step, "loss": run / 10, "where_loss": run_where / 10,
                                 "lr": sched.get_last_lr()[0], "seconds": time.time() - t0})
            print(f"step {step:6d}  loss {run / 10:.4f}  grounding {run_where / 10:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{(step - start) / (time.time() - t_start):.1f} it/s", flush=True)
            run = run_where = 0.0
        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, val, dev) | first_frame_grounding(model, first, dev)
            v["step"] = step
            log["val"].append(v)
            print(f"  val {v}", flush=True)
            torch.save({"model": model.state_dict(), "config": model.config(), "args": vars(args), "step": step},
                       out_dir / f"{args.tag}.pt")
            (ROOT / "results" / f"train_{args.tag}.json").write_text(json.dumps(log))
        if step % args.save_every == 0 and step < args.steps:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "step": step, "elapsed": time.time() - t0, "log": log}, state_path)
        if step >= args.steps:
            break
    log["seconds"] = time.time() - t0
    (ROOT / "results" / f"train_{args.tag}.json").write_text(json.dumps(log))
    state_path.unlink(missing_ok=True)
    print(f"done in {log['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
