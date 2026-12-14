"""Generate expert demonstrations with the scripted expert, in parallel shards.

    python scripts/generate.py --episodes 6000 --out data/train

Each episode executes the expert's action plus Gaussian noise (sigma drawn per episode from
0, 0.1, 0.2, 0.3 of the action range, on the motion components only) and records the clean
expert action as the label, so the data shows how to recover from small mistakes. Only
successful episodes are kept. Families are balanced.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from tinyvla.data import encode_frames, write_shard  # noqa: E402
from tinyvla.env import TabletopEnv  # noqa: E402
from tinyvla.expert import Expert  # noqa: E402
from tinyvla.tasks import FAMILIES, sample_task  # noqa: E402

NOISE = (0.0, 0.1, 0.2, 0.3)
MAX_STEPS = 150


def run_episode(env, task, rng, sigma):
    obs = env.reset(task)
    ex = Expert(env)
    fr, wr, pr, ac = [], [], [], []
    while env.t < MAX_STEPS:
        a = ex.act()
        fr.append(obs["front"]); wr.append(obs["wrist"]); pr.append(obs["proprio"]); ac.append(a.copy())
        executed = a.copy()
        executed[:4] += sigma * rng.standard_normal(4)
        obs = env.step(executed)
        if env.success():
            break
    return env.success(), {"front": np.stack(fr), "wrist": np.stack(wr), "proprio": np.stack(pr),
                           "actions": np.stack(ac).astype(np.float32)}, ex.regrasps


def make_shard(args):
    out, split, index, size, seed = args
    rng = np.random.default_rng([seed, index])
    env = TabletopEnv()
    episodes, failed, t0 = [], 0, time.time()
    while len(episodes) < size:
        family = FAMILIES[len(episodes) % len(FAMILIES)]
        task = sample_task(rng, split, family)
        sigma = float(rng.choice(NOISE))
        ok, ep, regrasps = run_episode(env, task, rng, sigma)
        if not ok:
            failed += 1
            continue
        ep["front"], ep["wrist"] = encode_frames(ep["front"]), encode_frames(ep["wrist"])
        ep["meta"] = {"instruction": task.instruction, "family": task.family, "target": task.target,
                      "ref": task.ref, "direction": task.direction, "objects": task.objects,
                      "trays": task.trays, "split": split, "noise": sigma, "regrasps": regrasps}
        episodes.append(ep)
    write_shard(Path(out) / f"shard_{index:03d}.npz", episodes)
    env.close()
    return index, sum(len(e["actions"]) for e in episodes), failed, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    n_shards = -(-args.episodes // args.shard_size)
    jobs = [(args.out, args.split, i, min(args.shard_size, args.episodes - i * args.shard_size), args.seed)
            for i in range(n_shards)]
    jobs = [j for j in jobs if not (Path(args.out) / f"shard_{j[2]:03d}.npz").exists()]
    t0, steps, failed = time.time(), 0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        for index, n, f, dt in pool.map(make_shard, jobs):
            steps += n
            failed += f
            print(f"shard {index:3d}: {n} steps, {f} failed episodes dropped, {dt:.0f} s  "
                  f"[total {time.time() - t0:.0f} s]", flush=True)
    print(f"done: {steps} steps, {failed} failed episodes dropped, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
