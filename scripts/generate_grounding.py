"""Single-frame grounding scenes for co-training (no expert, no actions).

    python scripts/generate_grounding.py --samples 100000

Each sample is one random training-split task (same objects, layouts and instruction templates
as the demonstrations, never a held-out object or the unseen corner), rendered with the arm at
a random pose (a quarter of the time at home), labelled with where the named object is and
where it should go. Behaviour cloning on its own learned to find the target from where the
gripper was already heading; here the gripper's position says nothing about the target, so the
only way to the label is through the words.

Written as memory-mappable .npy files (3.8 GB for 100,000 samples, about 2 min on 8 workers).
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tinyvla.env import TabletopEnv
from tinyvla.model import tokenize
from tinyvla.stream import grounding_targets
from tinyvla.tasks import FAMILIES, sample_task

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1000
START_X, START_Y, START_Z = (-0.22, 0.22), (-0.12, 0.20), (0.08, 0.26)


def make_chunk(args):
    index, seed = args
    rng = np.random.default_rng([seed, index])
    env = TabletopEnv()
    cols = {k: [] for k in ("front", "wrist", "proprio", "tokens", "where", "has_goal")}
    for i in range(CHUNK):
        task = sample_task(rng, "train", FAMILIES[i % len(FAMILIES)])
        start = None
        if rng.random() > 0.25:
            start = (np.array([rng.uniform(*START_X), rng.uniform(*START_Y), rng.uniform(*START_Z)]),
                     float(rng.uniform(-np.pi / 2, np.pi / 2)))
        obs = env.reset(task, start)
        meta = {"family": task.family, "target": task.target, "ref": task.ref, "direction": task.direction,
                "objects": task.objects, "trays": task.trays}
        where, _, has_goal = grounding_targets(meta, np.zeros((1, 5), np.float32))
        for k, v in (("front", obs["front"]), ("wrist", obs["wrist"]), ("proprio", obs["proprio"]),
                     ("tokens", np.array(tokenize(task.instruction), np.int64)), ("where", where),
                     ("has_goal", has_goal)):
            cols[k].append(v)
    env.close()
    return index, {k: np.stack(v) for k, v in cols.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--out", default=str(ROOT / "data/ground"))
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_chunks = args.samples // CHUNK
    n = n_chunks * CHUNK
    front = np.lib.format.open_memmap(out / "front.npy", "w+", np.uint8, (n, 96, 96, 3))
    wrist = np.lib.format.open_memmap(out / "wrist.npy", "w+", np.uint8, (n, 64, 64, 3))
    labels = {"proprio": np.zeros((n, 6), np.float32), "tokens": np.zeros((n, 16), np.int64),
              "where": np.zeros((n, 4), np.float32), "has_goal": np.zeros(n, bool)}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for done, (index, cols) in enumerate(pool.imap_unordered(make_chunk, [(i, args.seed) for i in range(n_chunks)]), 1):
            sl = slice(index * CHUNK, (index + 1) * CHUNK)
            front[sl], wrist[sl] = cols["front"], cols["wrist"]
            for k in labels:
                labels[k][sl] = cols[k]
            print(f"chunk {done}/{n_chunks}  [{time.time() - t0:.0f} s]", flush=True)
    front.flush()
    wrist.flush()
    np.savez(out / "labels.npz", **labels)
    print(f"done: {n} samples in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
