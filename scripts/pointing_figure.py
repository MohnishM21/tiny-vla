"""What the grounding head points at, on the first frame of evaluation tasks.

    python scripts/pointing_figure.py --checkpoint checkpoints/discrete.pt

The panels are fixed evaluation episodes (the same ones every time, not picked by outcome).
Each shows a 256 x 256 render of the front camera, brightened where the model puts its target
probability; the solid box is its top target patch and the dashed box its top goal patch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from tinyvla import plotting
from tinyvla.env import TabletopEnv
from tinyvla.scene import front_pixel

import evaluate  # noqa: E402  (scripts/ is on the path when run as a script)

ROOT = Path(__file__).resolve().parents[1]
PANELS = [("test_id", 1), ("test_combo", 2), ("test_combo", 3), ("test_phrase", 1), ("test_region", 2),
          ("test_crowded", 3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/discrete.pt"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    env = TabletopEnv()                      # renderer before CUDA (see rollouts.py)
    view = mujoco.Renderer(env.model, 256, 256)
    import torch
    policy = evaluate.Policy(args.checkpoint)
    model = policy.model
    panels = []
    for split, i in PANELS:
        task = evaluate.tasks_for(split, i + 1)[i]
        obs = env.reset(task)
        view.update_scene(env.data, camera="front")
        big = view.render().copy()
        t = lambda x: torch.from_numpy(x[None]).cuda()  # noqa: E731
        with torch.inference_mode():
            _, aux = model(t(obs["front"]), t(obs["wrist"]), t(obs["proprio"]),
                           torch.tensor([policy.tokenize(task.instruction)]).cuda(), where=True)
        prob = aux["point"].float().softmax(-1)[0].cpu().numpy().reshape(2, 12, 12)
        names = [o[0] for o in task.objects]
        pix = np.array([front_pixel((o[1], o[2], 0.02)) for o in task.objects])
        k = int(prob[0].argmax())
        centre = np.array([k % 12 * 8 + 4, k // 12 * 8 + 4])
        right = names[int(np.argmin(np.linalg.norm(pix - centre, axis=1)))] == task.target
        panels.append({"image": big, "target": prob[0], "goal": prob[1] if task.family != "pick" else None,
                       "instruction": task.instruction, "split": split, "right": right})
        print(f"{split}:{i} {task.instruction!r} pointer {'right' if right else 'wrong'}")
    view.close()
    for theme in plotting.THEMES:
        plotting.pointing(panels, Path(args.out), theme)


if __name__ == "__main__":
    main()
