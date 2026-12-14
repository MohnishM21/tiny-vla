"""README figures for GitHub's light and dark themes (same palette as the other projects).

Colour roles: blue = the trained model, orange = the scripted expert (the ceiling), green = a
second model variant. Failure categories use the muted text colour plus two series colours.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e8e7e3", "faint": "#b4b3ad",
              "series": ["#2a78d6", "#eb6834", "#1baf7a"], "band": 0.14},
    "dark": {"surface": "#0d1117", "text": "#ffffff", "muted": "#c3c2b7", "grid": "#262b33", "faint": "#5f5e58",
             "series": ["#3987e5", "#d95926", "#199e70"], "band": 0.22},
}
MODEL, EXPERT, OTHER = 0, 1, 2
SPLIT_LABELS = {"test_id": "Seen objects\nand wording", "test_combo": "Unseen colour/shape\ncombination",
                "test_phrase": "New instruction\nwording", "test_region": "Unseen corner\nof the table",
                "test_crowded": "7 objects\n(trained on 3-5)"}
SPLIT_SHORT = {"test_id": "Seen objects\nand wording", "test_combo": "Unseen\ncombination", "test_phrase": "New\nwording",
               "test_region": "Unseen\ncorner", "test_crowded": "7 objects"}
FAMILY_LABELS = {"pick": "Pick up", "place": "Put in tray", "relative": "Place next to", "stack": "Stack"}


def apply(theme: str) -> dict:
    th = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": th["surface"], "axes.facecolor": th["surface"], "savefig.facecolor": th["surface"],
        "text.color": th["text"], "axes.labelcolor": th["muted"], "axes.edgecolor": th["grid"],
        "xtick.color": th["muted"], "ytick.color": th["muted"], "axes.grid": True, "grid.color": th["grid"],
        "axes.axisbelow": True, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "axes.titlelocation": "left", "lines.linewidth": 2.0,
    })
    return th


def save(fig, out_dir: Path, stem: str, theme: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}_{theme}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _pct(ax, axis="x"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def outcome(ep: dict) -> str:
    """success | fumbled (right object, task failed) | wrong (lifted another object first) |
    hover (nothing lifted: reached the target but never closed the gripper near it) | nothing (other)."""
    if ep["success"]:
        return "success"
    if ep["first_lifted"] is not None:
        return "fumbled" if ep["first_lifted"] == ep["target"] else "wrong"
    g = ep.get("grasp")
    if g and g["min_xy"] <= 0.02 and not any(c[0] < 0.02 for c in g["closes"]):
        return "hover"
    return "nothing"


# ---------------------------------------------------------------------------------------------
def generalization(model: dict, expert: dict, out_dir: Path, theme: str, splits) -> None:
    """Left: success per split with 95% intervals, expert as the ceiling.
    Right: how the model's episodes ended."""
    th = apply(theme)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(splits))[::-1]
    s = np.array([model["splits"][k]["summary"]["all"]["success"] for k in splits])
    lo = np.array([model["splits"][k]["summary"]["all"]["ci95"][0] for k in splits])
    hi = np.array([model["splits"][k]["summary"]["all"]["ci95"][1] for k in splits])
    e = np.array([expert["splits"][k]["summary"]["all"]["success"] for k in splits])
    ax.barh(y, s, height=0.56, color=th["series"][MODEL], label="TinyVLA (6.4M parameters)", zorder=2)
    ax.errorbar(s, y, xerr=[s - lo, hi - s], fmt="none", ecolor=th["text"], elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter(e, y, marker="D", s=46, color=th["series"][EXPERT], edgecolor=th["surface"], linewidth=1.2,
               zorder=4, label="Scripted expert")
    for yi, v in zip(y, s):
        ax.text(0.015, yi, f"{v:.0%}", va="center", ha="left", fontsize=9, color="white", fontweight="bold", zorder=5)
    ax.set_yticks(y, [SPLIT_LABELS[k] for k in splits])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.04)
    _pct(ax)
    ax.set_xlabel("Episodes completed (200 per split, 95% interval)")
    ax.set_title("Success rate")
    ax.legend(loc="lower right", fontsize=9, bbox_to_anchor=(1.0, -0.33), ncol=2)

    cats = [("success", "Succeeded", th["series"][MODEL]), ("fumbled", "Right object, task failed", th["series"][EXPERT]),
            ("wrong", "Lifted the wrong object first", th["series"][OTHER]),
            ("hover", "Reached it, never closed the gripper", th["muted"]), ("nothing", "Lifted nothing, other", th["faint"])]
    left = np.zeros(len(splits))
    for key, lab, col in cats:
        frac = np.array([np.mean([outcome(ep) == key for ep in model["splits"][k]["episodes"]]) for k in splits])
        ax2.barh(y, frac, left=left, height=0.56, color=col, label=lab, edgecolor=th["surface"], linewidth=1.5, zorder=2)
        left += frac
    ax2.set_xlim(0, 1)
    _pct(ax2)
    ax2.set_title("How episodes ended")
    ax2.tick_params(axis="y", length=0)
    ax2.legend(loc="lower left", fontsize=9, bbox_to_anchor=(0.0, -0.40), ncol=2)
    fig.tight_layout()
    save(fig, out_dir, "generalization", theme)


def families(model: dict, out_dir: Path, theme: str, splits) -> None:
    """Success per split and task family, as an annotated grid."""
    th = apply(theme)
    fams = list(FAMILY_LABELS)
    grid = np.array([[model["splits"][k]["summary"][f]["success"] for f in fams] for k in splits])
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", [th["surface"], th["series"][MODEL]])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else th["text"], fontweight="bold")
    ax.set_xticks(range(len(fams)), [FAMILY_LABELS[f] for f in fams])
    ax.set_yticks(range(len(splits)), [SPLIT_LABELS[k].replace("\n", " ") for k in splits])
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Success by task type (50 episodes per cell)")
    fig.tight_layout()
    save(fig, out_dir, "families", theme)


def scaling(runs: dict, out_dir: Path, theme: str, splits) -> None:
    """Success against the number of demonstrations, one line per split."""
    th = apply(theme)
    ns = sorted(runs)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    styles = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]
    markers = ["o", "s", "^", "v", "D"]
    for k, ls, mk in zip(splits, styles, markers):
        v = [runs[n]["splits"][k]["summary"]["all"]["success"] for n in ns]
        ax.plot(ns, v, ls=ls, marker=mk, ms=8, color=th["series"][MODEL] if k == "test_id" else th["muted"],
                markeredgecolor=th["surface"], label=SPLIT_LABELS[k].replace("\n", " "), zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0, 1.02)
    _pct(ax, "y")
    ax.set_xlabel("Training demonstrations")
    ax.set_ylabel("Episodes completed")
    ax.set_title("More demonstrations")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save(fig, out_dir, "scaling", theme)


def pointing(panels: list, out_dir: Path, theme: str) -> None:
    """Front-camera views brightened by the target probability; solid box = top target patch,
    dashed box = top goal patch."""
    from matplotlib.patches import Rectangle
    from PIL import Image
    th = apply(theme)
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    import textwrap
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 4.75 * rows))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.08, hspace=0.42)
    split_names = {k: v.replace("\n", " ") for k, v in SPLIT_LABELS.items()}
    for ax, p in zip(axes.ravel(), panels):
        img = p["image"].astype(float) / 255
        size = img.shape[0]
        heat = np.asarray(Image.fromarray((p["target"] / p["target"].max() * 255).astype(np.uint8))
                          .resize((size, size), Image.BILINEAR), float) / 255
        ax.imshow(img * (0.28 + 0.72 * np.sqrt(heat))[..., None])
        cell = size / 12
        for probs, ls in ((p["target"], "-"), (p["goal"], "--")):
            if probs is None:
                continue
            k = int(probs.argmax())
            for colour, width in (("black", 4.0), ("white", 2.0)):
                ax.add_patch(Rectangle((k % 12 * cell, k // 12 * cell), cell, cell, fill=False, ec=colour,
                                       lw=width, ls=ls))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(textwrap.fill(f"\u201c{p['instruction']}\u201d", 40), fontsize=9.5, loc="left", fontweight="bold")
        ax.text(0.0, -0.03, f"{split_names[p['split']]}\npointer {'on the named object' if p['right'] else 'on another object'}",
                transform=ax.transAxes, va="top", fontsize=8.5, color=th["muted"], linespacing=1.4)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.text(0.01, 0.985, "Where the model points, first frame of fixed evaluation episodes",
             fontsize=11, fontweight="bold", va="top")
    fig.text(0.01, 0.955, "Brighter = more target probability.  Solid box: top target patch.  Dashed box: top goal patch.",
             fontsize=9.5, color=th["muted"], va="top")
    save(fig, out_dir, "pointing", theme)


SHAPE_LABELS = {"ball": "Ball\n(no turn)", "cylinder": "Cylinder\n(no turn)", "cube": "Cube\n(turn ≤ 45°)",
                "bar": "Bar\n(turn ≤ 90°)"}


def shapes(variants: dict, out_dir: Path, theme: str, splits) -> None:
    """Success by the target's shape (how far the wrist must turn to grip it), all test splits
    pooled, one bar per variant with a 95% interval."""
    from .env import shape_of
    th = apply(theme)
    names, keys = list(variants), list(SHAPE_LABELS)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    width = 0.8 / len(names)
    for j, name in enumerate(names):
        eps = [ep for k in splits for ep in variants[name]["splits"][k]["episodes"]]
        x = np.arange(len(keys)) + (j - (len(names) - 1) / 2) * width
        v, lo, hi = [], [], []
        for sh in keys:
            rs = [ep["success"] for ep in eps if shape_of(ep["target"]) == sh]
            p = np.mean(rs)
            n, z = len(rs), 1.96          # Wilson interval
            c = (p + z * z / (2 * n)) / (1 + z * z / n)
            h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            v.append(p), lo.append(p - max(0, c - h)), hi.append(min(1, c + h) - p)
        ax.bar(x, v, width=width * 0.92, color=th["series"][j % 3], label=name, zorder=2)
        ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=th["text"], elinewidth=1.0, capsize=2.5, zorder=3)
        for xi, vi, hi_ in zip(x, v, hi):
            ax.text(xi, vi + hi_ + 0.015, f"{vi:.0%}", ha="center", va="bottom", fontsize=8, color=th["muted"])
    ax.set_xticks(np.arange(len(keys)), [SHAPE_LABELS[k] for k in keys])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.08)
    _pct(ax, "y")
    ax.set_ylabel("Episodes completed")
    ax.set_title("Success by the object to be picked up (all test splits)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(names), fontsize=8.5)
    fig.tight_layout()
    save(fig, out_dir, "shapes", theme)


def grid(runs: dict, out_dir: Path, theme: str, splits, stem: str, title: str) -> None:
    """Success per run (rows) and test split (columns), as an annotated grid, with the mean over
    the splits in the last column."""
    th = apply(theme)
    names = list(runs)
    vals = np.array([[runs[n]["splits"][k]["summary"]["all"]["success"] for k in splits] for n in names])
    vals = np.column_stack([vals, vals.mean(1)])
    cols = [SPLIT_SHORT[k] for k in splits] + ["Mean"]
    fig, ax = plt.subplots(figsize=(9.0, 0.52 * len(names) + 1.5))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", [th["surface"], th["series"][MODEL]])
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else th["text"], fontweight="bold" if j == vals.shape[1] - 1 else "normal")
    ax.axvline(len(splits) - 0.5, color=th["surface"], linewidth=4)
    ax.set_xticks(range(len(cols)), cols, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title + " (200 episodes per cell)", pad=34)
    fig.tight_layout()
    save(fig, out_dir, stem, theme)
