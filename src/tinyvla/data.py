"""Demonstration storage: shards of episodes, images LZMA-compressed per episode and camera (lossless).

A shard (``.npz``) holds, for E episodes and S steps in total:
    actions (S, 5) float32     expert action labels (clean, even when noise was executed)
    proprio (S, 6) float32     grasp point xyz, sin/cos yaw, gripper opening
    ep_start (E + 1,) int64    step offsets of the episodes
    front, wrist               concatenated compressed image stacks, with *_off (E + 1,) byte offsets
    meta                       JSON list, one dict per episode (instruction, family, objects, noise...)
Episodes passed to ``write_shard`` may carry their images already compressed (bytes), so a
generator never has to hold raw frames for more than one episode.
"""

from __future__ import annotations

import json
import lzma
import struct
import zipfile
from pathlib import Path

import numpy as np


def encode_frames(frames: np.ndarray) -> bytes:
    return lzma.compress(np.ascontiguousarray(frames, dtype=np.uint8).tobytes(), preset=6)


def write_shard(path: str | Path, episodes: list[dict]) -> None:
    lens = [len(e["actions"]) for e in episodes]
    ep_start = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    out = {"actions": np.concatenate([e["actions"] for e in episodes]).astype(np.float32),
           "proprio": np.concatenate([e["proprio"] for e in episodes]).astype(np.float32),
           "ep_start": ep_start,
           "meta": np.array(json.dumps([e["meta"] for e in episodes]))}
    for cam in ("front", "wrist"):
        blobs = [e[cam] if isinstance(e[cam], bytes) else encode_frames(e[cam]) for e in episodes]
        out[cam] = np.frombuffer(b"".join(blobs), np.uint8)
        out[cam + "_off"] = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)
    np.savez(path, **out)


def _memmap_member(path: Path, name: str) -> np.ndarray:
    """Memory-map one array of an uncompressed ``.npz`` (as written by ``np.savez``) without reading it."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        n, m = struct.unpack("<HH", local[26:30])
        f.seek(info.header_offset + 30 + n + m)
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset)


def episode_count(path: str | Path) -> int:
    return len(np.load(path)["ep_start"]) - 1


class Shard:
    """Small arrays are loaded; the compressed images stay on disk, memory-mapped."""

    def __init__(self, path: str | Path):
        path = Path(path)
        z = np.load(path)
        self.actions, self.proprio, self.ep_start = z["actions"], z["proprio"], z["ep_start"]
        self.meta = json.loads(str(z["meta"]))
        self._img = {cam: (_memmap_member(path, cam), z[cam + "_off"]) for cam in ("front", "wrist")}

    def __len__(self) -> int:
        return len(self.meta)

    def length(self, i: int) -> int:
        return int(self.ep_start[i + 1] - self.ep_start[i])

    def frames(self, i: int, cam: str) -> np.ndarray:
        data, off = self._img[cam]
        raw = lzma.decompress(data[off[i]:off[i + 1]].tobytes())
        n = self.length(i)
        size = int(round(np.sqrt(len(raw) // (3 * n))))
        return np.frombuffer(raw, np.uint8).reshape(n, size, size, 3).copy()

    def episode(self, i: int) -> dict:
        s, e = self.ep_start[i], self.ep_start[i + 1]
        return {"front": self.frames(i, "front"), "wrist": self.frames(i, "wrist"),
                "actions": self.actions[s:e], "proprio": self.proprio[s:e], "meta": self.meta[i]}


def shards(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("shard_*.npz"))
