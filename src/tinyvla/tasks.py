"""Random tabletop tasks, their instructions, and the training and test splits.

Four task families:
    pick       "pick up the red cube"
    place      "put the red cube in the blue tray"
    relative   "put the red cube to the left of the green ball"
    stack      "stack the red cube on the white cylinder"

Splits (each test split changes one thing relative to training):
    train / test_id   seen objects, seen phrasings, 3-5 objects, nothing in the held-out corner
    test_combo        the target is a colour/shape combination never seen in training
    test_phrase       instruction templates never seen in training (all their words are seen)
    test_region       the target starts in a corner of the table where training never put anything
    test_crowded      7 objects instead of 3-5
"""

from __future__ import annotations

import numpy as np

from .env import DIRECTIONS, Task
from .scene import COLOURS, SHAPES, SHAPE_GEOM, TRAY_HALF, TRAY_WALL, object_name

FAMILIES = ("pick", "place", "relative", "stack")
SPLITS = ("train", "test_id", "test_combo", "test_phrase", "test_region", "test_crowded")

# one held-out combination per shape; every colour and every shape is still seen in training
HELD_OUT = (("red", "cube"), ("green", "cylinder"), ("blue", "ball"), ("yellow", "bar"))   # a tuple: iteration order must not depend on hashing
SEEN = [(c, s) for c in COLOURS for s in SHAPES if (c, s) not in HELD_OUT]

OBJ_X, OBJ_Y = (-0.21, 0.21), (-0.09, 0.19)          # object centres
TRAY_X, TRAY_Y = (-0.14, 0.14), (-0.03, 0.12)         # tray centres
REGION = ((0.08, 0.21), (0.08, 0.19))                 # held-out corner: front-left as the camera sees it
STACK_BASES = ("cube", "cylinder")
STACK_TOPS = ("cube", "cylinder", "bar")
RELATIVE_OFFSET = 0.10

DIRECTION_WORDS = {"left": "to the left of", "right": "to the right of", "front": "in front of", "behind": "behind"}
TEMPLATES = {
    "train": {
        "pick": ["pick up the {o}", "lift the {o}", "grab the {o}"],
        "place": ["put the {o} in the {t}", "place the {o} into the {t}", "drop the {o} in the {t}"],
        "relative": ["put the {o} {d} the {r}", "move the {o} {d} the {r}", "place the {o} {d} the {r}"],
        "stack": ["stack the {o} on the {r}", "put the {o} on top of the {r}", "place the {o} on the {r}"],
    },
    # new arrangements of words that all occur in the training templates
    "test_phrase": {
        "pick": ["pick the {o} up", "lift up the {o}"],
        "place": ["put the {o} into the {t}", "move the {o} into the {t}"],
        "relative": ["drop the {o} {d} the {r}"],
        "stack": ["stack the {o} on top of the {r}", "move the {o} on top of the {r}"],
    },
}


def words(text: str) -> list[str]:
    return text.replace(",", " ").split()


def vocabulary() -> list[str]:
    """Every word of the training templates and object names, in a fixed order."""
    v = {"<pad>", "<unk>"}
    for fam in TEMPLATES["train"].values():
        for tpl in fam:
            v.update(w for w in words(tpl) if "{" not in w)
    for d in DIRECTION_WORDS.values():
        v.update(words(d))
    v.update(COLOURS)
    v.update(SHAPES)
    v.add("tray")
    return ["<pad>", "<unk>"] + sorted(v - {"<pad>", "<unk>"})


def in_region(x: float, y: float) -> bool:
    return REGION[0][0] <= x <= REGION[0][1] and REGION[1][0] <= y <= REGION[1][1]


def _radius(name: str) -> float:
    return SHAPE_GEOM[name.split("_", 1)[1]][3]


def _clear_of_trays(x, y, r, trays, margin=0.02) -> bool:
    lim = TRAY_HALF + TRAY_WALL[0] * 2
    return all(abs(x - tx) > lim + r + margin or abs(y - ty) > lim + r + margin for _, tx, ty in trays)


def _clear_of_objects(x, y, r, placed, margin=0.035) -> bool:
    return all(np.hypot(x - px, y - py) > r + _radius(n) + margin for n, px, py, _ in placed)


def _phrase(colour_shape) -> str:
    return " ".join(colour_shape)


def sample_task(rng: np.random.Generator, split: str = "train", family: str | None = None) -> Task:
    """Draw one task. Rejection-samples layouts until every constraint of the split holds."""
    for _ in range(1000):
        task = _try_sample(rng, split, family)
        if task is not None:
            return task
    raise RuntimeError(f"could not sample a layout for {split}/{family}")


def _try_sample(rng, split, family):
    family = family or FAMILIES[rng.integers(len(FAMILIES))]
    pool = list(SEEN)
    tops = [c for c in (HELD_OUT if split == "test_combo" else SEEN)
            if family != "stack" or c[1] in STACK_TOPS]
    target = tops[rng.integers(len(tops))]
    chosen = [target]
    ref = None
    trays = []
    if family in ("relative", "stack"):
        cands = [c for c in pool if c not in chosen and (family != "stack" or c[1] in STACK_BASES)]
        ref = cands[rng.integers(len(cands))]
        chosen.append(ref)
    n_obj = 7 if split == "test_crowded" else int(rng.integers(3, 6))
    # hard distractors that share the target's colour or its shape
    same_colour = [c for c in pool if c[0] == target[0] and c not in chosen]
    same_shape = [c for c in pool if c[1] == target[1] and c not in chosen]
    for group in (same_colour, same_shape):
        if group and len(chosen) < n_obj and rng.random() < 0.6:
            chosen.append(group[rng.integers(len(group))])
    rest = [c for c in pool if c not in chosen]
    rng.shuffle(rest)
    chosen += rest[:n_obj - len(chosen)]

    tray_colours = list(COLOURS)
    rng.shuffle(tray_colours)
    n_trays = 2 if family == "place" else int(rng.integers(0, 2))
    region_free = split != "test_region"
    for c in tray_colours[:n_trays]:
        for _ in range(50):
            x, y = rng.uniform(*TRAY_X), rng.uniform(*TRAY_Y)
            lim = TRAY_HALF + 2 * TRAY_WALL[0]
            overlaps_region = (x + lim > REGION[0][0] and y + lim > REGION[1][0])
            if all(abs(x - tx) > 2 * lim + 0.03 or abs(y - ty) > 2 * lim + 0.03 for _, tx, ty in trays) \
                    and not overlaps_region:
                trays.append((f"tray_{c}", x, y))
                break
        else:
            return None
    if family == "place":
        ref_tray = trays[0][0]

    placed = []
    for i, c in enumerate(chosen):
        name = object_name(*c)
        r = _radius(name)
        want_region = split == "test_region" and i == 0
        for _ in range(100):
            if want_region:
                x, y = rng.uniform(*REGION[0]), rng.uniform(*REGION[1])
            else:
                x, y = rng.uniform(*OBJ_X), rng.uniform(*OBJ_Y)
                if in_region(x, y):
                    continue
            if _clear_of_objects(x, y, r, placed) and _clear_of_trays(x, y, r, trays):
                placed.append((name, x, y, float(rng.uniform(-np.pi, np.pi))))
                break
        else:
            return None

    direction = None
    if family == "relative":
        direction = list(DIRECTIONS)[rng.integers(4)]
        u = np.array(DIRECTIONS[direction])
        _, rx, ry, _ = placed[1]
        gx, gy = rx + RELATIVE_OFFSET * u[0], ry + RELATIVE_OFFSET * u[1]
        r = _radius(placed[0][0])
        others = [p for p in placed if p[0] != placed[0][0]]
        if not (OBJ_X[0] <= gx <= OBJ_X[1] and OBJ_Y[0] <= gy <= OBJ_Y[1]):
            return None
        if not (_clear_of_objects(gx, gy, r, others, margin=0.02) and _clear_of_trays(gx, gy, r, trays)):
            return None
        if region_free and in_region(gx, gy):
            return None
        # the target has to start well clear of the goal zone, or the task is done before it starts
        _, tx, ty, _ = placed[0]
        along = (tx - rx) * u[0] + (ty - ry) * u[1]
        perp = abs((ty - ry) * u[0] - (tx - rx) * u[1])
        if -0.02 <= along <= 0.23 and perp <= 0.09:
            return None

    names = {"o": _phrase(target)}
    if family == "place":
        names["t"] = ref_tray.split("_")[1] + " tray"
    if ref is not None:
        names["r"] = _phrase(ref)
    if direction is not None:
        names["d"] = DIRECTION_WORDS[direction]
    templates = TEMPLATES["test_phrase" if split == "test_phrase" else "train"][family]
    instruction = templates[rng.integers(len(templates))].format(**names)
    return Task(family=family, instruction=instruction, target=object_name(*target),
                ref=ref_tray if family == "place" else (object_name(*ref) if ref else None),
                direction=direction, objects=placed, trays=trays, split=split)
