"""Draw every README figure (light and dark) from results/*.json. Figures whose results are
missing are skipped.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

from tinyvla import plotting
from tinyvla.tasks import SPLITS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"
TEST_SPLITS = list(SPLITS[1:])
MAIN = "discrete_sample"        # discrete action tokens, decoded by sampling

# the action head: two losses for a continuous head, three decodings of one discrete head
HEADS = {"Continuous, L1 loss": "base",
         "Continuous, squared error": "mse",
         "Discrete, most likely bin": "discrete",
         "Discrete, expected value": "discrete_mean",
         "Discrete, sampled (main model)": MAIN}
# the shape figure compares three of them
SHAPE_HEADS = {"Continuous, L1 loss": "base", "Discrete, most likely bin": "discrete",
               "Discrete, sampled": MAIN}
# one change at a time from the main model, all decoded by sampling
VARIANTS = {"Main model": MAIN,
            "No grounding (plain behaviour cloning)": "disc_noground",
            "Grounding head, no grounding scenes": "disc_nocotrain",
            "No wrist camera": "disc_nowrist",
            "Predict 1 action, not a chunk of 8": "disc_chunk1",
            "Execute 4 actions per prediction": "discrete_exec4",
            "Instruction removed": "discrete_blank"}
SCALING = {1500: "disc_data1500", 3000: "disc_data3000", 6000: MAIN}


def load(tag: str):
    p = RES / f"eval_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def present(spec: dict) -> dict:
    runs = {name: load(tag) for name, tag in spec.items()}
    return {k: v for k, v in runs.items() if v}


def main():
    main_run, expert = load(MAIN), load("expert")
    for theme in plotting.THEMES:
        if main_run and expert:
            plotting.generalization(main_run, expert, OUT, theme, TEST_SPLITS)
            plotting.families(main_run, OUT, theme, TEST_SPLITS)
        heads = present(HEADS)
        if len(heads) > 1:
            plotting.grid(heads, OUT, theme, TEST_SPLITS, stem="heads", title="Action head and decoding")
        shape_runs = present(SHAPE_HEADS)
        if shape_runs:
            plotting.shapes(shape_runs, OUT, theme, TEST_SPLITS)
        variants = present(VARIANTS)
        if len(variants) > 1:
            plotting.grid(variants, OUT, theme, TEST_SPLITS, stem="ablations", title="One change at a time")
        runs = {n: load(t) for n, t in SCALING.items()}
        if all(runs.values()):
            plotting.scaling(runs, OUT, theme, TEST_SPLITS)
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
