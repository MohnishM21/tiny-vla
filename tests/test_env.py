import mujoco
import numpy as np
import pytest

from tinyvla.data import Shard, write_shard
from tinyvla.env import WORKSPACE, TabletopEnv, ik, reachable, wrap
from tinyvla.expert import Expert
from tinyvla.tasks import FAMILIES, HELD_OUT, REGION, SPLITS, TEMPLATES, in_region, sample_task, vocabulary, words
from tinyvla.scene import TRAY_HALF, TRAY_WALL


@pytest.fixture(scope="module")
def env():
    e = TabletopEnv(render=False)
    yield e
    e.close()


def test_inverse_kinematics_matches_forward_kinematics(env):
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = reachable(rng.uniform(WORKSPACE[:, 0], WORKSPACE[:, 1]))
        yaw = rng.uniform(-1.5, 1.5)
        env.data.qpos[env.arm_qpos] = ik(p, yaw)
        mujoco.mj_forward(env.model, env.data)
        q, psi = env.ee()
        assert np.allclose(q, p, atol=1e-9)
        assert abs(wrap(psi - yaw)) < 1e-9
        assert np.allclose(env.data.xmat[env.palm].reshape(3, 3)[:, 2], [0, 0, -1], atol=1e-9)


def _combo(name):
    return tuple(name.split("_"))


def test_training_split_never_shows_held_out_objects_or_the_corner():
    rng = np.random.default_rng(1)
    lim = TRAY_HALF + 2 * TRAY_WALL[0]
    for _ in range(400):
        t = sample_task(rng, "train")
        assert not any(_combo(o[0]) in HELD_OUT for o in t.objects)
        assert not any(in_region(o[1], o[2]) for o in t.objects)
        assert not any(x + lim > REGION[0][0] and y + lim > REGION[1][0] for _, x, y in t.trays)
        assert 3 <= len(t.objects) <= 5


def test_each_test_split_changes_its_one_factor():
    rng = np.random.default_rng(2)
    vocab = set(vocabulary())
    train_phrases = {tpl for fam in TEMPLATES["train"].values() for tpl in fam}
    for _ in range(100):
        t = sample_task(rng, "test_combo")
        assert _combo(t.target) in HELD_OUT
        assert all(_combo(o[0]) not in HELD_OUT for o in t.objects[1:])
        t = sample_task(rng, "test_region")
        x, y = t.objects[0][1:3]
        assert t.objects[0][0] == t.target and in_region(x, y)
        assert not any(in_region(o[1], o[2]) for o in t.objects[1:])
        assert len(sample_task(rng, "test_crowded").objects) == 7
    for fam, tpls in TEMPLATES["test_phrase"].items():
        for tpl in tpls:
            assert tpl not in train_phrases
            assert all(w in vocab for w in words(tpl) if "{" not in w)


def test_expert_solves_every_family_and_idling_never_succeeds(env):
    rng = np.random.default_rng(3)
    for fam in FAMILIES:
        task = sample_task(rng, "train", fam)
        env.reset(task)
        for _ in range(20):
            env.step(np.array([0, 0, 0, 0, -1.0]))
            assert not env.success()
        env.reset(task)
        ex = Expert(env)
        while not env.success() and env.t < 150:
            env.step(ex.act())
        assert env.success(), (fam, task.instruction)


def test_expert_gripper_phases_end_on_contact_not_on_a_timer(env):
    """The imitating policy sees one frame at a time, so the expert must not wait out a counter."""
    rng = np.random.default_rng(6)
    for fam in FAMILIES:
        env.reset(sample_task(rng, "train", fam))
        ex = Expert(env)
        lengths, prev, run = {}, ex.phase, 0
        while not env.success() and env.t < 150:
            a = ex.act()
            if ex.phase != prev:
                lengths.setdefault(prev, []).append(run)
                prev, run = ex.phase, 0
            run += 1
            if ex.phase == "approach" and np.linalg.norm(env.obj_pos(ex.task.target)[:2] - env.ee()[0][:2]) > 0.05:
                assert a[3] == 0.0          # no wrist turn while the object is out of the wrist camera
            env.step(a)
        assert max(lengths["close"]) <= 3, (fam, lengths)
        if fam != "pick":
            assert max(lengths["release"]) <= 3, (fam, lengths)


def test_no_task_is_solved_before_the_robot_moves(env):
    rng = np.random.default_rng(5)
    for split in SPLITS:
        for i in range(48):
            task = sample_task(rng, split, FAMILIES[i % 4])
            env.reset(task)
            for _ in range(3):
                env.step(np.array([0, 0, 0, 0, -1.0]))
            assert not env._condition(), (split, task.instruction)


def test_task_sampling_does_not_depend_on_the_hash_seed():
    """Python randomises string hashing per process; evaluation tasks must not change with it."""
    import subprocess
    import sys
    code = ("import numpy as np; from tinyvla.tasks import SPLITS, sample_task; "
            "print([sample_task(np.random.default_rng(i), s).instruction for s in SPLITS for i in range(3)])")
    runs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": str(h)}).stdout for h in (1, 2, 3)}
    assert len(runs) == 1


def test_shard_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    eps = [{"front": rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "proprio": rng.standard_normal((n, 6)).astype(np.float32),
            "actions": rng.uniform(-1, 1, (n, 5)).astype(np.float32),
            "meta": {"instruction": f"episode {n}"}} for n in (3, 7)]
    write_shard(tmp_path / "shard_000.npz", eps)
    sh = Shard(tmp_path / "shard_000.npz")
    assert len(sh) == 2
    for i, e in enumerate(eps):
        got = sh.episode(i)
        for k in ("front", "wrist", "proprio", "actions"):
            assert np.array_equal(got[k], e[k])
        assert got["meta"] == e["meta"]
