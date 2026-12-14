"""Tabletop environment: end-effector delta actions at 10 Hz on top of joint position servos.

Action (5,), each in [-1, 1]:
    dx, dy, dz      grasp-point displacement, scaled by MAX_DPOS (m per step)
    dyaw            gripper yaw change, scaled by MAX_DYAW (rad per step)
    grip            -1 open ... +1 closed
The new set-point is the *measured* pose plus the delta, so a blocked arm never winds up.
Analytic inverse kinematics turns the set-point into joint targets, interpolated over the
50 physics steps of each control step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import scene
from .scene import BASE_Y, L1, L2, L3, SHOULDER_Z, FINGER_MAX, SHAPE_GEOM, TRAY_HALF

CONTROL_DT = 0.1
MAX_DPOS = 0.025
MAX_DYAW = 0.25
WORKSPACE = np.array([[-0.25, 0.25], [-0.14, 0.22], [0.012, 0.30]])
HOME = (np.array([0.0, -0.10, 0.24]), 0.0)
ARM_JOINTS = ("yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll")
# as seen from the front camera, which faces the robot
DIRECTIONS = {"left": (1.0, 0.0), "right": (-1.0, 0.0), "front": (0.0, 1.0), "behind": (0.0, -1.0)}


@dataclass
class Task:
    family: str                      # pick | place | relative | stack
    instruction: str
    target: str                      # object name, e.g. "red_cube"
    ref: str | None = None           # object or tray name
    direction: str | None = None     # for "relative"
    objects: list = field(default_factory=list)   # (name, x, y, yaw)
    trays: list = field(default_factory=list)     # (name, x, y)
    split: str = "train"


def shape_of(name: str) -> str:
    return name.split("_", 1)[1]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


REACH = L1 + L2 - 0.02


def reachable(p: np.ndarray) -> np.ndarray:
    """Clamp a grasp-point target into the arm's reach, giving up height before horizontal distance."""
    p = np.array(p, dtype=float)
    dx, dy = p[0], p[1] - BASE_Y
    rho, b = np.hypot(dx, dy), p[2] + L3 - SHOULDER_Z
    if rho * rho + b * b > REACH * REACH:
        if rho < REACH - 1e-3:
            p[2] = np.sign(b) * np.sqrt(REACH ** 2 - rho ** 2) - L3 + SHOULDER_Z
        else:
            k = (REACH - 1e-3) / rho
            p[0], p[1] = dx * k, BASE_Y + dy * k
            p[2] = SHOULDER_Z - L3
    return p


def ik(p: np.ndarray, yaw: float) -> np.ndarray:
    """Joint angles that put the grasp point at ``p`` pointing straight down, fingers opening along ``yaw``."""
    dx, dy = p[0], p[1] - BASE_Y
    q1 = np.arctan2(-dx, dy)
    rho = np.hypot(dx, dy)
    a, b = rho, p[2] + L3 - SHOULDER_Z
    d2 = min(a * a + b * b, (L1 + L2 - 1e-4) ** 2)
    c3 = np.clip((d2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1.0, 1.0)
    q3 = np.arccos(c3)
    q2 = np.arctan2(a, b) - np.arctan2(L2 * np.sin(q3), L1 + L2 * np.cos(q3))
    q4 = np.pi - q2 - q3
    q5 = q1 - yaw
    return np.array([q1, q2, q3, q4, q5])


class TabletopEnv:
    def __init__(self, front_size: int = 96, wrist_size: int = 64, render: bool = True):
        self.model = mujoco.MjModel.from_xml_string(scene.build_xml((front_size,) * 2, (wrist_size,) * 2))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.substeps = int(round(CONTROL_DT / m.opt.timestep))
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.finger_qpos = [m.jnt_qposadr[m.joint(j).id] for j in ("finger_r", "finger_l")]
        self.site = m.site("grasp").id
        self.palm = m.body("palm").id
        self.finger_geoms = {m.body("finger_r").geomadr[0], m.body("finger_l").geomadr[0]}
        self.obj = {}
        for c, s in scene.OBJECTS:
            name = scene.object_name(c, s)
            b = m.body(name)
            self.obj[name] = dict(body=b.id, qpos=m.jnt_qposadr[b.jntadr[0]], qvel=m.jnt_dofadr[b.jntadr[0]],
                                  geom=b.geomadr[0], rest=SHAPE_GEOM[s][2])
        self.store = {n: m.body_pos[o["body"]].copy() for n, o in self.obj.items()}
        self.tray = {f"tray_{c}": m.body(f"tray_{c}").id for c in scene.COLOURS}
        self.tray_store = {n: m.body_pos[b].copy() for n, b in self.tray.items()}
        self.render_on = render
        if render:
            self.r_front = mujoco.Renderer(m, front_size, front_size)
            self.r_wrist = mujoco.Renderer(m, wrist_size, wrist_size)
        self.task: Task | None = None
        self.t = 0
        self._hold = 0

    # ------------------------------------------------------------------ state
    def ee(self) -> tuple[np.ndarray, float]:
        p = self.data.site_xpos[self.site].copy()
        x_axis = self.data.xmat[self.palm].reshape(3, 3)[:, 0]
        return p, float(np.arctan2(x_axis[1], x_axis[0]))

    def gripper_gap(self) -> float:
        return float(sum(self.data.qpos[a] for a in self.finger_qpos))

    def obj_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.obj[name]["body"]].copy()

    def obj_yaw(self, name: str) -> float:
        R = self.data.xmat[self.obj[name]["body"]].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def obj_speed(self, name: str) -> float:
        a = self.obj[name]["qvel"]
        return float(np.linalg.norm(self.data.qvel[a:a + 3]))

    def tray_pos(self, name: str) -> np.ndarray:
        return self.model.body_pos[self.tray[name]].copy()

    def touching(self, name: str) -> int:
        """Number of fingers in contact with an object."""
        g = self.obj[name]["geom"]
        hit = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == g and c.geom2 in self.finger_geoms:
                hit.add(c.geom2)
            elif c.geom2 == g and c.geom1 in self.finger_geoms:
                hit.add(c.geom1)
        return len(hit)

    def active(self) -> list[str]:
        return [o[0] for o in self.task.objects]

    # ------------------------------------------------------------------ episode
    def reset(self, task: Task, start: tuple[np.ndarray, float] | None = None) -> dict:
        """Lay out ``task`` and put the gripper at ``start`` = (position, yaw), HOME by default."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.task = task
        placed = {o[0]: o for o in task.objects}
        for name, o in self.obj.items():
            a = o["qpos"]
            if name in placed:
                _, x, y, yaw = placed[name]
                d.qpos[a:a + 3] = (x, y, o["rest"])
                d.qpos[a + 3:a + 7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
                m.body_gravcomp[o["body"]] = 0.0
            else:
                d.qpos[a:a + 3] = self.store[name]
                d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
                m.body_gravcomp[o["body"]] = 1.0
        trays = {t[0]: t for t in task.trays}
        for name, b in self.tray.items():
            m.body_pos[b] = (trays[name][1], trays[name][2], 0.0) if name in trays else self.tray_store[name]
        pos, yaw = HOME if start is None else start
        q = ik(reachable(np.asarray(pos, dtype=float)), yaw)
        d.qpos[self.arm_qpos] = q
        d.qpos[self.finger_qpos] = FINGER_MAX
        d.ctrl[:5] = q
        d.ctrl[5] = FINGER_MAX
        self.q_target = q
        mujoco.mj_forward(m, d)
        for _ in range(25):
            mujoco.mj_step(m, d)
        self.t = 0
        self._hold = 0
        self.initial = {n: self.obj_pos(n) for n in self.active()}
        return self.observe()

    def step(self, action: np.ndarray) -> dict:
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        p, yaw = self.ee()
        p_cmd = reachable(np.clip(p + a[:3] * MAX_DPOS, WORKSPACE[:, 0], WORKSPACE[:, 1]))
        q_new = ik(p_cmd, yaw + a[3] * MAX_DYAW)
        q_new[4] = self.q_target[4] + wrap(q_new[4] - self.q_target[4])
        q_new[4] = np.clip(q_new[4], -3.2, 3.2)
        grip = FINGER_MAX * (1.0 - a[4]) / 2.0
        q_old = self.q_target
        for k in range(self.substeps):
            self.data.ctrl[:5] = q_old + (k + 1) / self.substeps * (q_new - q_old)
            self.data.ctrl[5] = grip
            mujoco.mj_step(self.model, self.data)
        self.q_target = q_new
        self.t += 1
        self._hold = self._hold + 1 if self._condition() else 0
        return self.observe()

    def observe(self) -> dict:
        p, yaw = self.ee()
        obs = {"proprio": np.array([p[0], p[1], p[2], np.sin(yaw), np.cos(yaw), self.gripper_gap() / (2 * FINGER_MAX)],
                                   dtype=np.float32)}
        if self.render_on:
            self.r_front.update_scene(self.data, camera="front")
            obs["front"] = self.r_front.render().copy()
            self.r_wrist.update_scene(self.data, camera="wrist")
            obs["wrist"] = self.r_wrist.render().copy()
        return obs

    # ------------------------------------------------------------------ success
    def success(self) -> bool:
        """The task's condition has held for three control steps (0.3 s)."""
        return self._hold >= 3

    def _condition(self) -> bool:
        t = self.task
        tgt = self.obj_pos(t.target)
        rest = self.obj[t.target]["rest"]
        if t.family == "pick":
            return tgt[2] > rest + 0.06 and self.touching(t.target) == 2
        released = self.touching(t.target) == 0 and self.obj_speed(t.target) < 0.05
        if not released:
            return False
        if t.family == "place":
            c = self.tray_pos(t.ref)
            return bool(np.all(np.abs(tgt[:2] - c[:2]) < TRAY_HALF - 0.005) and tgt[2] < rest + 0.03)
        ref = self.obj_pos(t.ref)
        if t.family == "relative":
            u = np.array(DIRECTIONS[t.direction])
            delta = tgt[:2] - ref[:2]
            along, perp = float(delta @ u), abs(float(delta @ np.array([-u[1], u[0]])))
            ref_still = np.linalg.norm(ref[:2] - self.initial[t.ref][:2]) < 0.03
            return 0.05 <= along <= 0.18 and perp <= 0.06 and tgt[2] < rest + 0.01 and ref_still
        if t.family == "stack":
            top = ref[2] + SHAPE_GEOM[shape_of(t.ref)][2]
            return (np.linalg.norm(tgt[:2] - ref[:2]) < 0.025 and abs(tgt[2] - (top + rest)) < 0.012
                    and self.obj_speed(t.ref) < 0.05)
        raise ValueError(t.family)

    def lifted(self, height: float = 0.03) -> list[str]:
        """Objects currently lifted off their resting height (to see which one the policy picked)."""
        return [n for n in self.active() if self.obj_pos(n)[2] > self.obj[n]["rest"] + height]

    def close(self):
        if self.render_on:
            self.r_front.close()
            self.r_wrist.close()
