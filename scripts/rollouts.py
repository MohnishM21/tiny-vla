"""Record the trained model carrying out instructions, for the README animation and filmstrip.

    python scripts/rollouts.py --checkpoint checkpoints/discrete.pt --decode sample

The policy sees the usual 96x96 and 64x64 images; a separate 256x256 render of the same
camera is recorded for display only. Tasks come from the evaluation splits (episode numbers
chosen with --pick); each panel is labelled with the instruction and the split it comes from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tinyvla.env import TabletopEnv

import evaluate  # noqa: E402  (scripts/ is on the path when run as a script)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = {"test_id": "seen objects", "test_combo": "unseen object", "test_phrase": "new wording",
               "test_region": "unseen corner", "test_crowded": "7 objects"}


def record(policy, env, task, size=256, max_steps=150):
    view = mujoco.Renderer(env.model, size, size)
    obs = env.reset(task)
    tokens = policy.tokenize(task.instruction)
    frames, plan = [], []

    def grab():
        view.update_scene(env.data, camera="front")
        frames.append(view.render().copy())

    grab()
    while env.t < max_steps and not env.success():
        if not plan:
            plan = list(policy([obs], [tokens])[0][:policy.exec_horizon])
        obs = env.step(plan.pop(0))
        grab()
    for _ in range(5):
        frames.append(frames[-1])
    view.close()
    return frames, env.success()


def _lines(d, text, font, width):
    """Greedy word wrap to ``width`` pixels."""
    out, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and d.textlength(trial, font=font) > width:
            out.append(line)
            line = word
        else:
            line = trial
    return out + [line]


def label(img: np.ndarray, top: str, bottom: str) -> Image.Image:
    """Instruction across the top (wrapped), outcome along the bottom, on white strips."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    step = 15
    top_lines = _lines(d, top, font, im.width - 16)
    bottom_lines = _lines(d, bottom, font, im.width - 16)
    for y0, lines in ((3, top_lines), (im.height - 3 - step * len(bottom_lines), bottom_lines)):
        w = max(d.textlength(t, font=font) for t in lines)
        d.rectangle([3, y0 - 1, 11 + w, y0 + step * len(lines)], fill=(255, 255, 255))
        for k, t in enumerate(lines):
            d.text((7, y0 + k * step), t, fill=(20, 20, 20), font=font)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/discrete.pt"))
    ap.add_argument("--decode", default="sample", choices=["argmax", "mean", "sample"])
    ap.add_argument("--pick", nargs="+", default=["test_combo:0", "test_combo:1", "test_phrase:2", "test_region:3"],
                    help="split:episode pairs from the evaluation task lists")
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    # The renderer has to exist before CUDA starts in this process: otherwise Windows hands its
    # OpenGL context to the discrete GPU, which shades a little differently from the integrated
    # GPU the training images were rendered on.
    env = TabletopEnv()
    policy = evaluate.Policy(args.checkpoint, decode=args.decode)
    clips = []
    for item in args.pick:
        split, i = item.split(":")
        task = evaluate.tasks_for(split, int(i) + 1)[int(i)]
        frames, ok = record(policy, env, task)
        print(f"{split}:{i} {task.instruction!r}: {'success' if ok else 'failed'} in {len(frames) - 6} steps")
        end = f"{SPLIT_NAMES[split]} - {'done' if ok else 'failed'}"
        clips.append([label(f, task.instruction, end if k >= len(frames) - 6 else SPLIT_NAMES[split])
                      for k, f in enumerate(frames)])
    n = max(len(c) for c in clips)
    gif = []
    for t in range(0, n, 2):
        tiles = [c[min(t, len(c) - 1)] for c in clips]
        canvas = Image.new("RGB", (sum(x.width for x in tiles) + 6 * (len(tiles) - 1), tiles[0].height), "white")
        x = 0
        for tile in tiles:
            canvas.paste(tile, (x, 0))
            x += tile.width + 6
        gif.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    gif[0].save(out / "rollouts.gif", save_all=True, append_images=gif[1:], duration=100, loop=0, optimize=True)
    print(f"wrote {out / 'rollouts.gif'} ({(out / 'rollouts.gif').stat().st_size / 1e6:.1f} MB, {len(gif)} frames)")


if __name__ == "__main__":
    main()
