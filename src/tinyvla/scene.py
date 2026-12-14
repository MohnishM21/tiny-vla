"""MuJoCo scene: a 5-joint arm with a parallel gripper, a table, and a pool of objects and trays.

Every colour/shape combination exists once in the model. Objects not used in an episode
float far from the table with gravity compensation on, so one compiled model (and one
renderer) serves every episode.

World frame: z up, table top at z = 0, the robot base at y = BASE_Y reaching along +y.
The main camera faces the robot from across the table, and spatial words follow its view:
"left" is +x, "in front of" is +y (towards the camera), "behind" is -y.
"""

from __future__ import annotations

COLOURS = {
    "red": (0.85, 0.12, 0.10),
    "green": (0.12, 0.62, 0.20),
    "blue": (0.12, 0.30, 0.90),
    "yellow": (0.95, 0.82, 0.08),
    "purple": (0.55, 0.18, 0.72),
    "white": (0.95, 0.95, 0.95),
}
SHAPES = ("cube", "cylinder", "ball", "bar")

# geometry of each shape: MuJoCo type, size, resting height of the centre, footprint radius
SHAPE_GEOM = {
    "cube": ("box", (0.02, 0.02, 0.02), 0.02, 0.029),
    "cylinder": ("cylinder", (0.02, 0.025), 0.025, 0.02),
    "ball": ("sphere", (0.022,), 0.022, 0.022),
    "bar": ("box", (0.045, 0.014, 0.014), 0.014, 0.047),
}
TRAY_HALF = 0.06          # inner half-width of a tray
TRAY_WALL = (0.006, 0.022)  # wall half-thickness and height
TRAY_RADIUS = 0.085

BASE_Y = -0.30
SHOULDER_Z = 0.12
L1, L2 = 0.31, 0.29       # upper arm, forearm
HAND = 0.04               # wrist pitch axis to the roll joint
GRASP = 0.079             # roll joint (palm) to the grasp point, 1.5 cm above the fingertips
L3 = HAND + GRASP
FINGER_MAX = 0.042        # opening of each finger (gap = 2x)

OBJECTS = [(c, s) for c in COLOURS for s in SHAPES]


FRONT_CAMERA = ((0.0, 0.62, 0.78), (0.0, -0.03, 0.0), 42)   # position, look-at point, vertical field of view


def _camera_axes(pos, target):
    import numpy as np
    f = np.subtract(target, pos, dtype=float)
    f /= np.linalg.norm(f)
    x = np.cross(f, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    return x, np.cross(x, f), -f


def look_at(pos, target) -> str:
    """MuJoCo ``xyaxes`` for a camera at ``pos`` looking at ``target`` with world z up."""
    x, y, _ = _camera_axes(pos, target)
    return " ".join(f"{v:.4f}" for v in (*x, *y))


def front_pixel(xyz, size: int = 96):
    """(column, row) of a world point in the front camera image (pinhole model, row 0 at the top)."""
    import numpy as np
    pos, target, fovy = FRONT_CAMERA
    x, y, z = _camera_axes(pos, target)
    d = np.subtract(xyz, pos, dtype=float)
    depth = -(d @ z)
    f = size / 2 / np.tan(np.radians(fovy) / 2)
    return size / 2 + f * (d @ x) / depth, size / 2 - f * (d @ y) / depth


def object_name(colour: str, shape: str) -> str:
    return f"{colour}_{shape}"


def _object_xml(i: int, colour: str, shape: str) -> str:
    gtype, size, _, _ = SHAPE_GEOM[shape]
    rgb = COLOURS[colour]
    extra = ' condim="6" friction="1 0.02 0.004"' if shape == "ball" else ""
    return (f'    <body name="{object_name(colour, shape)}" pos="{3 + 0.25 * i:.2f} 0 0.5">\n'
            f'      <freejoint/>\n'
            f'      <geom class="obj" type="{gtype}" size="{" ".join(map(str, size))}" '
            f'rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1"{extra}/>\n'
            f'    </body>\n')


def _tray_xml(i: int, colour: str) -> str:
    rgb = COLOURS[colour]
    h, t = TRAY_WALL[1], TRAY_WALL[0]
    a = TRAY_HALF + t
    rgba = f"{rgb[0]} {rgb[1]} {rgb[2]} 1"
    walls = "".join(
        f'      <geom class="tray" type="box" pos="{x} {y} {h / 2}" size="{sx} {sy} {h / 2}" rgba="{rgba}"/>\n'
        for x, y, sx, sy in ((a, 0, t, a + t), (-a, 0, t, a + t), (0, a, a + t, t), (0, -a, a + t, t)))
    return (f'    <body name="tray_{colour}" pos="{-3 - 0.3 * i:.2f} 0 0">\n'
            f'      <geom class="tray" type="box" pos="0 0 0.002" size="{a + t} {a + t} 0.002" rgba="{rgba}"/>\n'
            f'{walls}    </body>\n')


def build_xml(front_size=(96, 96), wrist_size=(64, 64)) -> str:
    objects = "".join(_object_xml(i, c, s) for i, (c, s) in enumerate(OBJECTS))
    trays = "".join(_tray_xml(i, c) for i, c in enumerate(COLOURS))
    w = max(front_size[0], wrist_size[0], 256)
    return f"""<mujoco model="tabletop">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <statistic extent="1" center="0 0 0.1"/>
  <visual>
    <global offwidth="{w}" offheight="{w}"/>
    <map znear="0.01" zfar="20" shadowclip="1.2"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
  </visual>
  <default>
    <joint damping="1" armature="0.01"/>
    <geom solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <default class="link"><geom type="capsule" rgba="0.30 0.32 0.36 1" contype="0" conaffinity="0"/></default>
    <default class="finger"><geom type="box" rgba="0.18 0.18 0.20 1" condim="4" friction="1.5 0.02 0.0001" density="2000"/></default>
    <default class="obj"><geom condim="4" friction="1 0.02 0.0001" density="500"/></default>
    <default class="tray"><geom condim="3" friction="0.8 0.01 0.0001"/></default>
  </default>
  <asset>
    <texture name="wood" type="2d" builtin="checker" rgb1="0.62 0.55 0.46" rgb2="0.58 0.51 0.42" width="64" height="64"/>
    <material name="table" texture="wood" texrepeat="10 10" specular="0.05"/>
    <texture name="sky" type="skybox" builtin="flat" rgb1="0.82 0.84 0.86" rgb2="0.82 0.84 0.86" width="32" height="32"/>
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="0.4 0.2 1.5" dir="-0.3 -0.15 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <geom name="table" type="box" pos="0 -0.02 -0.025" size="0.5 0.42 0.025" material="table" friction="0.8 0.01 0.0001"/>
    <camera name="front" pos="{" ".join(map(str, FRONT_CAMERA[0]))}" xyaxes="{look_at(*FRONT_CAMERA[:2])}" fovy="{FRONT_CAMERA[2]}"/>
    <body name="base" pos="0 {BASE_Y} 0">
      <geom type="cylinder" size="0.06 0.03" pos="0 0 0.03" rgba="0.2 0.2 0.22 1"/>
      <body name="turret" pos="0 0 0.06" gravcomp="1">
        <joint name="yaw" axis="0 0 1" range="-2.6 2.6"/>
        <geom type="cylinder" size="0.045 0.03" pos="0 0 0.03" rgba="0.25 0.26 0.29 1" mass="1"/>
        <body name="upper" pos="0 0 {SHOULDER_Z - 0.06}" gravcomp="1">
          <joint name="shoulder" axis="-1 0 0" range="-0.6 2.2"/>
          <geom class="link" fromto="0 0 0 0 0 {L1}" size="0.025" mass="0.6"/>
          <body name="forearm" pos="0 0 {L1}" gravcomp="1">
            <joint name="elbow" axis="-1 0 0" range="-0.2 2.8"/>
            <geom class="link" fromto="0 0 0 0 0 {L2}" size="0.02" mass="0.4"/>
            <body name="hand" pos="0 0 {L2}" gravcomp="1">
              <joint name="wrist_pitch" axis="-1 0 0" range="-1.2 3.4"/>
              <geom class="link" fromto="0 0 0 0 0 {HAND}" size="0.018" mass="0.2"/>
              <body name="palm" pos="0 0 {HAND}" gravcomp="1">
                <joint name="wrist_roll" axis="0 0 1" range="-3.3 3.3"/>
                <geom type="box" size="0.055 0.022 0.012" pos="0 0 0.012" rgba="0.25 0.26 0.29 1" mass="0.15" contype="0" conaffinity="0"/>
                <camera name="wrist" pos="0 0.045 0.03" xyaxes="1 0 0 0 -0.872 -0.490" fovy="75"/>
                <site name="grasp" pos="0 0 {GRASP}" size="0.004" rgba="1 0 0 0"/>
                <body name="finger_r" pos="0.008 0 0.024" gravcomp="1">
                  <joint name="finger_r" type="slide" axis="1 0 0" range="0 {FINGER_MAX}" damping="2"/>
                  <geom class="finger" size="0.008 0.013 0.035" pos="0 0 0.035"/>
                </body>
                <body name="finger_l" pos="-0.008 0 0.024" gravcomp="1">
                  <joint name="finger_l" type="slide" axis="-1 0 0" range="0 {FINGER_MAX}" damping="2"/>
                  <geom class="finger" size="0.008 0.013 0.035" pos="0 0 0.035"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
{objects}{trays}  </worldbody>
  <equality>
    <joint joint1="finger_l" joint2="finger_r" polycoef="0 1 0 0 0" solref="0.005 1"/>
  </equality>
  <actuator>
    <position name="yaw" joint="yaw" kp="300" kv="30" forcerange="-40 40"/>
    <position name="shoulder" joint="shoulder" kp="400" kv="40" forcerange="-60 60"/>
    <position name="elbow" joint="elbow" kp="300" kv="30" forcerange="-40 40"/>
    <position name="wrist_pitch" joint="wrist_pitch" kp="100" kv="8" forcerange="-15 15"/>
    <position name="wrist_roll" joint="wrist_roll" kp="60" kv="4" forcerange="-10 10"/>
    <position name="gripper" joint="finger_r" kp="250" kv="5" ctrlrange="0 {FINGER_MAX}" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""
