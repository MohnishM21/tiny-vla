"""Closed-loop evaluation in the simulator, with simulator workers in parallel and batched inference.

    python scripts/evaluate.py --checkpoint models/tinyvla.pt --decode sample
    python scripts/evaluate.py --policy expert
    python scripts/evaluate.py --checkpoint checkpoints/base.pt --language blank --splits test_id

Each split gets the same tasks for every policy (seeded by split and episode number), balanced
across the four families. An episode succeeds when the task's condition holds for 0.3 s within
150 steps (15 s). Also recorded per episode: the first object lifted, to tell grounding errors
(the wrong object) from manipulation errors (the right object, dropped or misplaced), and a grasp
log (closest approach to the target, and where the gripper was each time it closed) that sorts
episodes that lifted nothing by cause. Results go to results/eval_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pipe, Process
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from tinyvla.tasks import FAMILIES, SPLITS, sample_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 150
EVAL_SEED = 12345


class GraspLog:
    """Where the gripper was relative to the target each time it closed, to sort failed grasps by cause."""

    def __init__(self, env):
        self.env = env
        self.min_xy = np.inf          # closest horizontal approach to the target (m)
        self.closes = []              # [xy distance, height above the grasp height, wrist yaw error] per close
        self.pinched = False          # both fingers touched the target at some point
        self.grip = -1.0

    def before(self, action):
        from tinyvla.env import shape_of, wrap
        from tinyvla.expert import grasp_yaw
        env, name = self.env, self.env.task.target
        p, yaw = env.ee()
        obj = env.obj_pos(name)
        xy = float(np.linalg.norm(p[:2] - obj[:2]))
        self.min_xy = min(self.min_xy, xy)
        if action[4] > 0 >= self.grip and len(self.closes) < 20:
            dz = float(p[2] - (max(obj[2], 0.02) + 0.002))
            dyaw = float(abs(wrap(grasp_yaw(shape_of(name), env.obj_yaw(name), yaw) - yaw)))
            self.closes.append([round(xy, 4), round(dz, 4), round(dyaw, 3)])
        self.grip = float(action[4])

    def after(self):
        self.pinched |= self.env.touching(self.env.task.target) == 2

    def report(self) -> dict:
        return {"min_xy": round(float(self.min_xy), 4), "closes": self.closes, "pinched": bool(self.pinched)}


def worker(conn):
    from tinyvla.env import TabletopEnv
    from tinyvla.expert import Expert
    env = TabletopEnv()
    expert = first = log = None
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            obs = env.reset(arg)
            expert, first, log = Expert(env), None, GraspLog(env)
            conn.send(obs)
        elif cmd in ("step", "expert"):
            action = np.asarray(expert.act() if cmd == "expert" else arg)
            log.before(action)
            obs = env.step(action)
            log.after()
            lifted = env.lifted()
            if first is None and lifted:
                first = lifted[0]
            conn.send((obs, env.success(), first))
        elif cmd == "log":
            conn.send(log.report())
        else:
            env.close()
            return


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def tasks_for(split: str, n: int):
    s = SPLITS.index(split)
    return [sample_task(np.random.default_rng([EVAL_SEED, s, i]), split, FAMILIES[i % len(FAMILIES)])
            for i in range(n)]


class Policy:
    def __init__(self, path, language="normal", exec_horizon=1, decode="argmax"):
        import torch
        from tinyvla.model import Config, TinyVLA, tokenize
        ck = torch.load(path, map_location="cuda", weights_only=False)
        self.model = TinyVLA(Config(**ck["config"])).cuda().eval()
        self.model.load_state_dict(ck["model"])
        self.torch, self.tokenize = torch, tokenize
        self.language, self.exec_horizon, self.decode = language, exec_horizon, decode
        torch.manual_seed(0)                       # for sampled decoding

    def tokens(self, task, rng):
        if self.language == "blank":
            return [0] * 16
        return self.tokenize(task.instruction)

    def __call__(self, obs_list, token_list):
        t = self.torch
        f = t.from_numpy(np.stack([o["front"] for o in obs_list])).cuda()
        w = t.from_numpy(np.stack([o["wrist"] for o in obs_list])).cuda()
        p = t.from_numpy(np.stack([o["proprio"] for o in obs_list])).cuda()
        k = t.tensor(token_list).cuda()
        with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
            out = self.model(f, w, p, k)
            return self.model.decode(out.float(), self.decode).cpu().numpy()


def run_split(split, tasks, conns, policy, exec_horizon):
    results = []
    queue = list(enumerate(tasks))
    slots = {}
    rng = np.random.default_rng(0)

    def start(c):
        if not queue:
            return
        i, task = queue.pop(0)
        c.send(("reset", task))
        slots[c] = {"i": i, "task": task, "obs": c.recv(), "plan": [], "steps": 0,
                    "tokens": policy.tokens(task, rng) if policy else None}

    for c in conns:
        start(c)
    while slots:
        need = [c for c, s in slots.items() if not s["plan"]]
        if policy and need:
            chunks = policy([slots[c]["obs"] for c in need], [slots[c]["tokens"] for c in need])
            for c, ch in zip(need, chunks):
                slots[c]["plan"] = list(ch[:exec_horizon])
        for c, s in slots.items():
            c.send(("step", s["plan"].pop(0)) if policy else ("expert", None))
        for c in list(slots):
            s = slots[c]
            s["obs"], ok, first = c.recv()
            s["steps"] += 1
            if ok or s["steps"] >= MAX_STEPS:
                t = s["task"]
                c.send(("log", None))
                results.append({"i": s["i"], "family": t.family, "success": bool(ok), "steps": s["steps"],
                                "first_lifted": first, "target": t.target, "instruction": t.instruction,
                                "n_objects": len(t.objects), "grasp": c.recv()})
                del slots[c]
                start(c)
    return sorted(results, key=lambda r: r["i"])


NEAR = 0.02           # "reached the target": gripper centre within 2 cm horizontally
CLOSE_TOL = (0.012, 0.015, 0.3)   # a close counts as on target within 1.2 cm, 1.5 cm high, 0.3 rad of wrist yaw


def no_lift_cause(r) -> str:
    """Why an episode that never lifted anything failed, from its grasp log."""
    g = r.get("grasp")
    if g is None:
        return "unknown"
    if g["min_xy"] > NEAR:
        return "never reached"
    near = [c for c in g["closes"] if c[0] < NEAR]
    if not near:
        return "never closed near it"
    xy, dz, dyaw = min(near, key=lambda c: c[0] + abs(c[1]))
    if xy > CLOSE_TOL[0]:
        return "closed off-centre"
    if dz > CLOSE_TOL[1]:
        return "closed too high"
    if dyaw > CLOSE_TOL[2]:
        return "wrist misaligned"
    return "closed on target, no lift"


def summarize(results):
    out = {}
    for fam in (None,) + FAMILIES:
        rs = [r for r in results if fam is None or r["family"] == fam]
        k = sum(r["success"] for r in rs)
        lifted = [r for r in rs if r["first_lifted"]]
        out[fam or "all"] = {"n": len(rs), "success": k / max(1, len(rs)), "ci95": wilson(k, len(rs)),
                             "lifted_nothing": 1 - len(lifted) / max(1, len(rs)),
                             "wrong_object": sum(r["first_lifted"] != r["target"] for r in lifted) / max(1, len(lifted)),
                             "steps_success": float(np.mean([r["steps"] for r in rs if r["success"]] or [np.nan]))}
        causes = [no_lift_cause(r) for r in rs if not r["first_lifted"] and not r["success"]]
        out[fam or "all"]["no_lift_causes"] = {c: causes.count(c) / max(1, len(rs)) for c in sorted(set(causes))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--policy", default="model", choices=["model", "expert"])
    ap.add_argument("--splits", nargs="+", default=list(SPLITS[1:]))
    ap.add_argument("--episodes", type=int, default=200, help="per split, balanced across the four families")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exec", type=int, default=1, help="actions of each predicted chunk to execute before re-planning")
    ap.add_argument("--language", default="normal", choices=["normal", "blank"])
    ap.add_argument("--decode", default="argmax", choices=["argmax", "mean", "sample"],
                    help="how a discrete head's bins become an action")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    policy = None if args.policy == "expert" else Policy(args.checkpoint, args.language, args.exec, args.decode)
    tag = args.tag or ("expert" if policy is None else Path(args.checkpoint).stem)
    conns, procs = [], []
    for _ in range(args.workers):
        a, b = Pipe()
        p = Process(target=worker, args=(b,), daemon=True)
        p.start()
        conns.append(a)
        procs.append(p)
    report = {"checkpoint": args.checkpoint, "policy": args.policy, "language": args.language, "exec": args.exec,
              "decode": args.decode,
              "episodes": args.episodes, "splits": {}}
    for split in args.splits:
        t0 = time.time()
        res = run_split(split, tasks_for(split, args.episodes), conns, policy, args.exec)
        summ = summarize(res)
        report["splits"][split] = {"summary": summ, "episodes": res, "seconds": time.time() - t0}
        fam = "  ".join(f"{f} {summ[f]['success']:.0%}" for f in FAMILIES)
        print(f"{tag} {split:12s} success {summ['all']['success']:.1%} "
              f"[{summ['all']['ci95'][0]:.0%}, {summ['all']['ci95'][1]:.0%}]  ({fam})  "
              f"lifted nothing {summ['all']['lifted_nothing']:.0%}, wrong object first in "
              f"{summ['all']['wrong_object']:.0%} of the rest  [{time.time() - t0:.0f} s]", flush=True)
        causes = summ["all"]["no_lift_causes"]
        if causes:
            print("    nothing lifted: " + ", ".join(f"{k} {v:.0%}" for k, v in
                                                    sorted(causes.items(), key=lambda kv: -kv[1])), flush=True)
    for c in conns:
        c.send(("close", None))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"eval_{tag}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
