"""Training samples streamed from the compressed shards.

Each data-loader worker keeps a buffer of decoded episodes, draws random (episode, step)
samples from it, and every few draws swaps one buffered episode for a freshly decoded one.
Memory stays at a few hundred MB per worker however large the dataset is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .data import Shard, episode_count
from .env import DIRECTIONS
from .expert import RELATIVE_OFFSET
from .model import GRID, WHERE_SCALE, WHERE_SHIFT, tokenize
from .scene import front_pixel


def grounding_targets(meta: dict, actions: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """Labels for the "where" head: (target xy, goal xy) scaled, the step of the first gripper
    close (the target sits at its start position until then), and whether there is a goal."""
    pos = {o[0]: np.array(o[1:3]) for o in meta["objects"]} | {t[0]: np.array(t[1:3]) for t in meta["trays"]}
    target = pos[meta["target"]]
    family = meta["family"]
    if family == "pick":
        goal = np.zeros(2)
    elif family == "relative":
        goal = pos[meta["ref"]] + RELATIVE_OFFSET * np.array(DIRECTIONS[meta["direction"]])
    else:
        goal = pos[meta["ref"]]
    closes = np.nonzero(actions[:, 4] > 0)[0]
    first_close = int(closes[0]) if len(closes) else len(actions)
    where = (np.concatenate([target, goal]) - np.tile(WHERE_SHIFT, 2)) / WHERE_SCALE
    return where.astype(np.float32), first_close, family != "pick"


def patch_labels(where: np.ndarray) -> np.ndarray:
    """Front-camera patch (of the 12 x 12 grid) holding the target and the goal, from scaled "where" labels."""
    xy = where.reshape(2, 2) * WHERE_SCALE + np.array(WHERE_SHIFT)
    out = []
    for x, y in xy:
        u, v = front_pixel((x, y, 0.02))
        cell = 96 // GRID
        out.append(int(np.clip(v // cell, 0, GRID - 1)) * GRID + int(np.clip(u // cell, 0, GRID - 1)))
    return np.array(out, dtype=np.int64)


def where_mask(t: int, first_close: int, has_goal: bool) -> np.ndarray:
    return np.array([t < first_close] * 2 + [has_goal] * 2, dtype=np.float32)


def episode_index(paths, max_episodes: int | None = None) -> list[tuple[int, int]]:
    """(shard, episode) pairs, interleaved across shards so a prefix is balanced across them."""
    counts = [episode_count(p) for p in paths]
    pairs = [(s, e) for e in range(max(counts)) for s in range(len(paths)) if e < counts[s]]
    return pairs[:max_episodes] if max_episodes else pairs


class DemoStream(IterableDataset):
    def __init__(self, paths, chunk: int, max_episodes: int | None = None, buffer: int = 32,
                 swap_every: int = 16, seed: int = 0):
        self.paths, self.chunk, self.buffer, self.swap_every, self.seed = list(paths), chunk, buffer, swap_every, seed
        self.index = episode_index(self.paths, max_episodes)

    def _episode(self, shards, s, e):
        if s not in shards:
            shards[s] = Shard(self.paths[s])
        ep = shards[s].episode(e)
        ep["tokens"] = np.array(tokenize(ep["meta"]["instruction"]), dtype=np.int64)
        ep["where"], ep["first_close"], ep["has_goal"] = grounding_targets(ep["meta"], ep["actions"])
        ep["patch"] = patch_labels(ep["where"])
        return ep

    def sample(self, ep, t):
        n = len(ep["actions"])
        idx = np.arange(t, t + self.chunk)
        mask = (idx < n).astype(np.float32)
        actions = ep["actions"][np.minimum(idx, n - 1)]
        return {"front": ep["front"][t], "wrist": ep["wrist"][t], "proprio": ep["proprio"][t],
                "tokens": ep["tokens"], "actions": actions, "mask": mask,
                "where": ep["where"], "patch": ep["patch"],
                "where_mask": where_mask(t, ep["first_close"], ep["has_goal"])}

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.seed, wid])
        mine = self.index[wid::nw]
        shards: dict = {}
        buf = [self._episode(shards, *mine[i]) for i in rng.choice(len(mine), min(self.buffer, len(mine)), replace=False)]
        k = 0
        while True:
            ep = buf[rng.integers(len(buf))]
            yield self.sample(ep, int(rng.integers(len(ep["actions"]))))
            k += 1
            if k % self.swap_every == 0:
                buf[rng.integers(len(buf))] = self._episode(shards, *mine[rng.integers(len(mine))])


class GroundingStream(IterableDataset):
    """Co-training samples from scripts/generate_grounding.py: one frame, an instruction and the
    "where" labels, no actions. The image arrays are memory-mapped, so workers share one copy."""

    def __init__(self, root, seed: int = 0):
        self.root, self.seed = Path(root), seed

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng([self.seed, 1000 + (info.id if info else 0)])
        front = np.load(self.root / "front.npy", mmap_mode="r")
        wrist = np.load(self.root / "wrist.npy", mmap_mode="r")
        lab = dict(np.load(self.root / "labels.npz"))
        while True:
            i = int(rng.integers(len(front)))
            yield {"front": np.array(front[i]), "wrist": np.array(wrist[i]), "proprio": lab["proprio"][i],
                   "tokens": lab["tokens"][i], "where": lab["where"][i], "patch": patch_labels(lab["where"][i]),
                   "where_mask": where_mask(0, 1, bool(lab["has_goal"][i]))}


def random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random translation by up to ``pad`` pixels (replicate padding), per image, on (B, H, W, 3) uint8."""
    B, H, W, _ = x.shape
    y = torch.nn.functional.pad(x.permute(0, 3, 1, 2).float(), (pad,) * 4, mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    oy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = (oy[:, None] + torch.arange(H, device=x.device)[None])[:, :, None].expand(B, H, W)
    cols = (ox[:, None] + torch.arange(W, device=x.device)[None])[:, None, :].expand(B, H, W)
    b = torch.arange(B, device=x.device)[:, None, None].expand(B, H, W)
    return y.permute(0, 2, 3, 1)[b, rows, cols].round().to(torch.uint8)
