"""Scripted expert: a closed-loop pick-and-place state machine that reads the true simulator state.

Phases: approach (above the object, yaw aligned) -> descend -> close -> lift -> transport
(above the goal) -> lower -> release -> retreat. It re-plans from the true state every step,
so it recovers from its own slips and from noise injected into the executed actions; if the
object is not in the gripper after lifting, or falls out on the way, it goes back to approach.

The policy that imitates it sees one frame at a time, so every decision is made on something
that frame shows: the wrist turns only once the gripper is over the object (where the wrist
camera sees how the object lies), the lift starts when both fingers touch the object, and the
retreat starts when the fingers are open and clear. No phase ends on a step counter, except
as a fallback.
"""

from __future__ import annotations

import numpy as np

from .env import DIRECTIONS, MAX_DPOS, MAX_DYAW, TabletopEnv, shape_of, wrap
from .scene import SHAPE_GEOM

HOVER = 0.10
CARRY = 0.13
RETREAT = 0.15
TRAY_WALL_TOP = 0.022
RELATIVE_OFFSET = 0.10
ALIGN_RADIUS = 0.03     # turn the wrist only within this distance of the object (wrist camera view)
OPEN_GAP = 0.06         # fingers count as clear of the object above this gap


def grasp_yaw(shape: str, obj_yaw: float, current: float) -> float:
    """Gripper yaw (fingers close along it) nearest the current yaw that grips the object across."""
    if shape == "cube":
        period, base = np.pi / 2, obj_yaw
    elif shape == "bar":
        period, base = np.pi, obj_yaw + np.pi / 2
    else:
        return current
    k = np.round((current - base) / period)
    return base + k * period


class Expert:
    def __init__(self, env: TabletopEnv):
        self.env = env
        self.task = env.task
        self.phase = "approach"
        self.timer = 0
        self.last_z = None
        self.regrasps = 0

    def _goto(self, target: np.ndarray, p: np.ndarray, yaw_err: float = 0.0, grip: float = -1.0) -> np.ndarray:
        a = np.zeros(5)
        a[:3] = np.clip((target - p) / MAX_DPOS, -1.0, 1.0)
        a[3] = np.clip(yaw_err / MAX_DYAW, -1.0, 1.0)
        a[4] = grip
        return a

    def _goal(self) -> tuple[np.ndarray, float]:
        """Where the target object's centre should go, and the height to lower it to."""
        env, t = self.env, self.task
        rest = env.obj[t.target]["rest"]
        if t.family == "place":
            c = env.tray_pos(t.ref)
            return c[:2], TRAY_WALL_TOP + 0.008 + rest
        ref = env.obj_pos(t.ref)
        if t.family == "relative":
            u = np.array(DIRECTIONS[t.direction])
            return ref[:2] + RELATIVE_OFFSET * u, rest + 0.004
        if t.family == "stack":
            top = ref[2] + SHAPE_GEOM[shape_of(t.ref)][2]
            return ref[:2], top + rest + 0.006
        raise ValueError(t.family)

    def _switch(self, phase: str):
        self.phase, self.timer, self.last_z = phase, 0, None

    def act(self) -> np.ndarray:
        env, t = self.env, self.task
        p, yaw = env.ee()
        obj = env.obj_pos(t.target)
        shape = shape_of(t.target)
        grasp_z = max(obj[2], 0.02) + 0.002
        self.timer += 1

        # state-based ends of the two gripper phases, checked first so that the step on which
        # the condition first holds already gets the next phase's action
        if self.phase == "close" and (env.touching(t.target) == 2 or self.timer > 8):
            self._switch("lift")
        if self.phase == "release" and ((env.touching(t.target) == 0 and env.gripper_gap() > OPEN_GAP)
                                        or self.timer > 8):
            self._switch("retreat")

        if self.phase in ("lift", "transport", "lower"):
            dropped = env.touching(t.target) == 0 and obj[2] < p[2] - 0.05
            if dropped or (self.phase == "lift" and self.timer > 4 and env.touching(t.target) < 2):
                self.regrasps += 1
                self._switch("approach")

        if self.phase == "approach":
            psi = grasp_yaw(shape, env.obj_yaw(t.target), yaw)
            target = np.array([obj[0], obj[1], HOVER])
            near = np.linalg.norm(obj[:2] - p[:2]) < ALIGN_RADIUS
            if p[2] < HOVER - 0.03 and np.linalg.norm(obj[:2] - p[:2]) > 0.02:
                target[:2] = p[:2]                      # rise before moving sideways
            err = target - p
            if np.linalg.norm(err[:2]) < 0.01 and abs(err[2]) < 0.015 and abs(wrap(psi - yaw)) < 0.05:
                self._switch("descend")
            return self._goto(target, p, wrap(psi - yaw) if near else 0.0)

        if self.phase == "descend":
            psi = grasp_yaw(shape, env.obj_yaw(t.target), yaw)
            target = np.array([obj[0], obj[1], grasp_z])
            if (np.linalg.norm(target[:2] - p[:2]) < 0.006 and p[2] - grasp_z < 0.005) or self.timer > 25:
                self._switch("close")
            return self._goto(target, p, wrap(psi - yaw))

        if self.phase == "close":
            return self._goto(p, p, grip=1.0)

        if self.phase == "lift":
            target = np.array([p[0], p[1], CARRY])
            if p[2] > CARRY - 0.01:
                self._switch("hold" if t.family == "pick" else "transport")
            return self._goto(target, p, grip=1.0)

        if self.phase == "hold":
            return self._goto(np.array([p[0], p[1], CARRY]), p, grip=1.0)

        goal_xy, goal_z = self._goal()
        offset = obj - p                                # object centre relative to the grasp point

        if self.phase == "transport":
            target = np.array([goal_xy[0] - offset[0], goal_xy[1] - offset[1], CARRY])
            if p[2] < CARRY - 0.03:
                target[:2] = p[:2]
            if np.linalg.norm(obj[:2] - goal_xy) < 0.006 and abs(p[2] - CARRY) < 0.02:
                self._switch("lower")
            return self._goto(target, p, grip=1.0)

        if self.phase == "lower":
            target = np.array([goal_xy[0] - offset[0], goal_xy[1] - offset[1], goal_z - offset[2]])
            stalled = self.last_z is not None and self.last_z - p[2] < 0.001 and self.timer > 3
            self.last_z = p[2]
            if abs(p[2] - target[2]) < 0.004 or stalled or self.timer > 20:
                self._switch("release")
            return self._goto(target, p, grip=1.0)

        if self.phase == "release":
            return self._goto(p, p, grip=-1.0)

        if self.phase == "retreat":
            return self._goto(np.array([p[0], p[1], RETREAT]), p, grip=-1.0)

        raise ValueError(self.phase)
