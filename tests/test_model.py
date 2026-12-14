import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinyvla.data import write_shard  # noqa: E402
from tinyvla.model import MAX_WORDS, WHERE_SCALE, WHERE_SHIFT, WORD_ID, Config, TinyVLA, tokenize  # noqa: E402
from tinyvla.scene import front_pixel  # noqa: E402
from tinyvla.stream import (DemoStream, GroundingStream, grounding_targets, patch_labels,  # noqa: E402
                            random_shift, where_mask)


def batch(B=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 256, (B, 96, 96, 3), dtype=torch.uint8, generator=g),
            torch.randint(0, 256, (B, 64, 64, 3), dtype=torch.uint8, generator=g),
            torch.rand(B, 6, generator=g),
            torch.tensor([tokenize("put the purple cube in the green tray")] * B))


def test_tokenizer_pads_and_marks_unknown_words():
    ids = tokenize("Pick up the purple teapot")
    assert len(ids) == MAX_WORDS
    assert ids[:5] == [WORD_ID["pick"], WORD_ID["up"], WORD_ID["the"], WORD_ID["purple"], WORD_ID["<unk>"]]
    assert ids[5:] == [0] * (MAX_WORDS - 5)


@pytest.mark.parametrize("head", ["continuous", "discrete"])
@pytest.mark.parametrize("wrist", [True, False])
def test_output_shapes_and_decoding(head, wrist):
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=8, head=head, wrist=wrist)).eval()
    out = model(*batch())
    assert out.shape == ((4, 8, 5, 256) if head == "discrete" else (4, 8, 5))
    a = model.decode(out)
    assert a.shape == (4, 8, 5) and a.abs().max() <= 1


def test_loss_ignores_steps_past_the_end_of_the_episode():
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=4)).eval()
    out = model(*batch())
    actions = torch.zeros(4, 4, 5)
    mask = torch.tensor([[1.0, 1, 0, 0]] * 4)
    other = actions.clone()
    other[:, 2:] = 0.7
    assert torch.equal(model.loss(out, actions, mask), model.loss(out, other, mask))


def test_l1_and_mse_losses_on_a_rare_large_label():
    """One step in ten says "turn" (+1), the rest say 0: predicting 0 costs the same as predicting
    the mean under L1 (the median is 0), but MSE prefers the mean."""
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=1)).eval()
    actions = torch.zeros(10, 1, 5)
    actions[0, 0, 3] = 1.0
    mask = torch.ones(10, 1)
    zero, mean = torch.zeros(10, 1, 5), torch.zeros(10, 1, 5)
    mean[:, 0, 3] = 0.1
    assert model.loss(zero, actions, mask) < model.loss(mean, actions, mask)                 # L1: median wins
    assert model.loss(mean, actions, mask, "mse") < model.loss(zero, actions, mask, "mse")   # MSE: mean wins
    assert torch.isclose(model.loss(zero, actions, mask, "mse"), torch.tensor(1.0 / 50))


def test_grounding_outputs_masking_and_switch_off():
    b = batch()
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=4)).eval()
    out, aux = model(*b, where=True)
    assert out.shape == (4, 4, 5) and aux["xy"].shape == (4, 4) and aux["point"].shape == (4, 2, 144)
    assert torch.equal(model(*b), out)
    mask = torch.tensor([[1.0, 1, 0, 0]] * 4)                  # target labelled, goal not
    other = aux["xy"].clone()
    other[:, 2:] += 5.0
    assert model.where_loss(aux["xy"], other, mask).item() == 0.0
    patch = torch.tensor([[3, 7]] * 4)
    assert model.point_loss(aux["point"], patch, mask) == model.point_loss(aux["point"], torch.tensor([[3, 99 % 144]] * 4), mask)
    plain = TinyVLA(Config(d=64, layers=2, heads=4, chunk=4, ground=False)).eval()
    assert plain(*b, where=True)[1] is None


def test_patch_labels_name_the_patch_that_shows_the_object():
    for x, y in ((0.0, 0.05), (-0.2, -0.1), (0.15, 0.18)):
        where = (np.array([x, y, x, y]) - np.tile(WHERE_SHIFT, 2)) / WHERE_SCALE
        u, v = front_pixel((x, y, 0.02))
        assert patch_labels(where).tolist() == [int(v // 8) * 12 + int(u // 8)] * 2


def test_grounding_labels_follow_the_task():
    acts = np.zeros((10, 5), np.float32)
    acts[:, 4] = -1.0
    acts[6:, 4] = 1.0                       # gripper first closes at step 6
    base = {"target": "red_bar", "direction": None, "trays": [["tray_green", 0.0, 0.05]],
            "objects": [["red_bar", 0.1, 0.0, 0.0], ["blue_cube", -0.1, 0.1, 0.0]]}

    def metres(w):
        return w.reshape(2, 2) * WHERE_SCALE + np.array(WHERE_SHIFT)

    w, first_close, has_goal = grounding_targets(base | {"family": "place", "ref": "tray_green"}, acts)
    assert first_close == 6 and has_goal
    assert np.allclose(metres(w), [[0.1, 0.0], [0.0, 0.05]], atol=1e-6)
    w, _, _ = grounding_targets(base | {"family": "relative", "ref": "blue_cube", "direction": "behind"}, acts)
    assert np.allclose(metres(w)[1], [-0.1, 0.0], atol=1e-6)       # 10 cm behind (-y) the blue cube
    _, _, has_goal = grounding_targets(base | {"family": "pick", "ref": None}, acts)
    assert not has_goal
    assert where_mask(5, 6, True).tolist() == [1, 1, 1, 1]
    assert where_mask(6, 6, False).tolist() == [0, 0, 0, 0]


def test_discrete_bins_round_trip_within_half_a_bin():
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=2, head="discrete"))
    a = torch.rand(3, 2, 5) * 2 - 1
    logits = torch.nn.functional.one_hot(model.to_bins(a), 256).float()
    assert (model.decode(logits) - a).abs().max() <= 1 / 255 + 1e-6


def test_small_model_fits_a_fixed_batch():
    torch.manual_seed(0)
    model = TinyVLA(Config(d=64, layers=2, heads=4, chunk=4, dropout=0.0))
    b = batch(4)
    target = torch.rand(4, 4, 5) * 2 - 1
    mask = torch.ones(4, 4)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    first = None
    for _ in range(300):
        loss = model.loss(model(*b), target, mask)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_random_shift_translates_by_at_most_the_padding():
    x = torch.zeros(16, 20, 20, 3, dtype=torch.uint8)
    x[:, 10, 10] = 255
    y = random_shift(x, pad=4)
    assert y.shape == x.shape
    for img in y:
        r, c = torch.nonzero(img[..., 0] == 255)[0].tolist()
        assert abs(r - 10) <= 4 and abs(c - 10) <= 4


def test_stream_yields_chunks_with_end_of_episode_mask(tmp_path):
    rng = np.random.default_rng(0)
    eps = [{"front": rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "proprio": np.zeros((n, 6), np.float32),
            "actions": np.arange(n * 5, dtype=np.float32).reshape(n, 5),
            "meta": {"instruction": "lift the white ball", "family": "pick", "target": "white_ball", "ref": None,
                     "direction": None, "objects": [["white_ball", 0.1, 0.05, 0.0]], "trays": []}}
           for n in (5, 3)]
    write_shard(tmp_path / "shard_000.npz", eps)
    stream = DemoStream([tmp_path / "shard_000.npz"], chunk=4, buffer=2, swap_every=4)
    it = iter(stream)
    for _ in range(40):
        s = next(it)
        assert s["front"].shape == (96, 96, 3) and s["wrist"].shape == (64, 64, 3)
        assert s["tokens"][0] == WORD_ID["lift"]
        assert s["where"].shape == (4,) and s["where_mask"].tolist() == [0, 0, 0, 0]   # pick, gripper "closed"
        assert s["patch"].shape == (2,)
        valid = int(s["mask"].sum())
        assert 1 <= valid <= 4
        if valid < 4:      # past the end the last action is repeated
            assert np.array_equal(s["actions"][valid:], np.repeat(s["actions"][valid - 1:valid], 4 - valid, 0))


def test_grounding_stream_reads_scenes_and_masks_missing_goals(tmp_path):
    n = 6
    np.save(tmp_path / "front.npy", np.zeros((n, 96, 96, 3), np.uint8))
    np.save(tmp_path / "wrist.npy", np.zeros((n, 64, 64, 3), np.uint8))
    has_goal = np.arange(n) % 2 == 0
    np.savez(tmp_path / "labels.npz", proprio=np.zeros((n, 6), np.float32), where=np.ones((n, 4), np.float32),
             tokens=np.array([tokenize("lift the red ball")] * n), has_goal=has_goal)
    it = iter(GroundingStream(tmp_path))
    masks = set()
    for _ in range(30):
        s = next(it)
        assert s["front"].shape == (96, 96, 3) and s["wrist"].shape == (64, 64, 3) and s["where"].shape == (4,)
        masks.add(tuple(s["where_mask"].tolist()))
    assert masks == {(1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 0.0, 0.0)}
