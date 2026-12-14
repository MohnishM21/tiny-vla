"""Why the policy does not turn its wrist or let go: measurements on the model's own training frames.

    python scripts/wrist_diagnosis.py --checkpoint checkpoints/base.pt

1. Fit per action dimension: on frames where the expert's action is large (|a| > 0.5), does the
   model's first predicted action have the right sign and size?
2. Linear probes on the final features (the input of the action head), split by episode: frames
   with the gripper within 3 cm of a cube or bar, before the grasp. "gate": is the expert turning
   the wrist on this frame? "direction": which way (on the frames where it turns)?
3. Release: on the first frame on which the expert opens the gripper to let go of the object, how
   often does the model's action open it? For a discrete head, under each decoding: most likely
   bin, expected value, and the probability that a sample opens it. Also, for a discrete head, the
   probability that a sample opens the gripper on frames where the expert keeps it closed.
4. Refit of the yaw row of a continuous action head on the frozen features, once with L1 and once
   with squared error. The patched models are saved as checkpoints/<tag>_refit_<loss>.pt so that
   they can be evaluated in closed loop with evaluate.py.

Writes results/wrist_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tinyvla.data import Shard
from tinyvla.env import shape_of, wrap
from tinyvla.expert import ALIGN_RADIUS, grasp_yaw
from tinyvla.model import Config, TinyVLA, tokenize

ROOT = Path(__file__).resolve().parents[1]
DIMS = ("dx", "dy", "dz", "dyaw", "grip")


def collect(model, shards):
    """Features of every action query, first predicted actions, labels and frame annotations."""
    K = model.cfg.chunk
    feats = {}
    hook = model.out.register_forward_hook(lambda m, i, o: feats.__setitem__("x", i[0].float()))
    H, pred, lab, ep_id, near, err, release, holding = [], [], [], [], [], [], [], []
    for s_i, path in enumerate(shards):
        sh = Shard(path)
        for i in range(len(sh)):
            m = sh.meta[i]
            a0, n = sh.ep_start[i], sh.length(i)
            A, P = sh.actions[a0:a0 + n], sh.proprio[a0:a0 + n]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(torch.from_numpy(sh.frames(i, "front")).cuda(), torch.from_numpy(sh.frames(i, "wrist")).cuda(),
                            torch.from_numpy(P).cuda(), torch.tensor([tokenize(m["instruction"])] * n).cuda())
            idx = np.minimum(np.arange(n)[:, None] + np.arange(K)[None], n - 1)
            H.append(feats["x"].half().cpu())
            # first frame of each release: grip label goes from close (+1) to open (-1)
            for t in np.where((A[1:, 4] < 0) & (A[:-1, 4] > 0))[0] + 1:
                g = out[t, 0, 4].float()
                if model.cfg.head == "discrete":
                    p = g.softmax(-1)
                    v = torch.linspace(-1, 1, model.cfg.bins, device=p.device)
                    r = {"argmax": float(v[p.argmax()]), "mean": float((p * v).sum()), "p_open": float(p[v < 0].sum())}
                else:
                    r = {"value": float(g.clamp(-1, 1))}
                release.append(dict(r, family=m["family"]))
            if model.cfg.head == "discrete":
                # frames where the expert keeps the gripper closed (not the last one before a release)
                hold = np.where((A[:, 4] > 0) & (A[np.minimum(np.arange(n) + 1, n - 1), 4] > 0))[0]
                if len(hold):
                    p = out[hold, 0, 4].float().softmax(-1)
                    v = torch.linspace(-1, 1, model.cfg.bins, device=p.device)
                    holding.append(p[:, v < 0].sum(-1).cpu().numpy())
            pred.append(model.decode(out.float())[:, 0].cpu().numpy())
            lab.append(A[idx])
            ep_id += [s_i * 10000 + i] * n
            # frames near a cube or bar before the grasp, and the wrist's yaw error there
            shape = shape_of(m["target"])
            _, ox, oy, oyaw = next(o for o in m["objects"] if o[0] == m["target"])
            close = int(np.argmax(A[:, 4] > 0)) if (A[:, 4] > 0).any() else n
            yaw = np.arctan2(P[:, 3], P[:, 4])
            e = np.array([wrap(grasp_yaw(shape, oyaw, y) - y) for y in yaw])
            nr = (np.hypot(P[:, 0] - ox, P[:, 1] - oy) < ALIGN_RADIUS) & (np.arange(n) < close) & (P[:, 2] > 0.08)
            near.append(nr & (shape in ("cube", "bar")))
            err.append(e)
    hook.remove()
    return (torch.cat(H), np.concatenate(pred), np.concatenate(lab), np.array(ep_id),
            np.concatenate(near), np.concatenate(err), release, holding)


def split_episodes(ep_id, frac=0.2, seed=0):
    eps = np.unique(ep_id)
    test = np.random.default_rng(seed).choice(eps, int(len(eps) * frac), replace=False)
    return np.isin(ep_id, test)


def probe(X, y, test, steps=2000):
    """Logistic regression on standardised features; held-out accuracy and the majority rate."""
    X = torch.as_tensor(X).float().cuda()
    y = torch.as_tensor(y).float().cuda()
    te = torch.as_tensor(test).cuda()
    mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-6
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(X[~te] @ w + b, y[~te]) + 1e-3 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = ((X[te] @ w + b > 0).float() == y[te]).float().mean().item()
    base = max(y[te].mean().item(), 1 - y[te].mean().item())
    return {"frames": int(len(y)), "held_out_accuracy": acc, "majority_rate": base}


def refit(H, labels, test, w0, b0, loss, steps=3000):
    """Refit only the yaw output (weights over the frozen features) on all chunk positions."""
    H = H.cuda().float()
    Y = torch.as_tensor(labels[..., 3]).cuda()
    tr = torch.as_tensor(~test).cuda()
    Htr, Ytr = H[tr], Y[tr]
    w, b = w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    opt = torch.optim.Adam([w, b], lr=3e-3)
    for _ in range(steps):
        sel = torch.randint(0, len(Htr), (65536,), device="cuda")
        e = Htr[sel] @ w + b - Ytr[sel]
        l = e.abs().mean() if loss == "l1" else e.square().mean()
        opt.zero_grad()
        l.backward()
        opt.step()
    return w.detach(), b.detach()


def yaw_stats(pred, label):
    """On frames where the expert turns the wrist: sign agreement and mean |prediction|; elsewhere:
    mean |prediction|."""
    turn = np.abs(label) > 0.5
    return {"turn_frames": int(turn.sum()), "sign_right": float(np.mean(np.sign(pred[turn]) == np.sign(label[turn]))),
            "mean_abs_on_turn_frames": float(np.abs(pred[turn]).mean()),
            "mean_abs_elsewhere": float(np.abs(pred[~turn]).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/base.pt"))
    ap.add_argument("--shards", type=int, default=6, help="training shards to use (every third one)")
    args = ap.parse_args()
    tag = Path(args.checkpoint).stem
    ck = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    model = TinyVLA(Config(**ck["config"])).cuda().eval()
    model.load_state_dict(ck["model"])
    shards = sorted((ROOT / "data/train").glob("shard_*.npz"))[::3][:args.shards]
    H, pred, lab, ep_id, near, err, release, holding = collect(model, shards)
    test = split_episodes(ep_id)
    print(f"{tag}: {len(pred)} frames from {len(np.unique(ep_id))} training episodes")

    report = {"checkpoint": args.checkpoint, "frames": int(len(pred)), "fit": {}}
    for d, name in enumerate(DIMS):
        big = np.abs(lab[:, 0, d]) > 0.5
        report["fit"][name] = {"share_of_frames": float(big.mean()),
                               "sign_right": float(np.mean(np.sign(pred[big, d]) == np.sign(lab[big, 0, d]))),
                               "mean_abs_prediction": float(np.abs(pred[big, d]).mean())}
        print(f"  {name:5s} |label| > 0.5 on {big.mean():5.1%} of frames: sign right "
              f"{report['fit'][name]['sign_right']:.0%}, mean |prediction| {report['fit'][name]['mean_abs_prediction']:.2f}")

    X = H[:, 0].numpy()
    turning = np.abs(lab[:, 0, 3]) > 0.5
    report["probe_gate"] = probe(X[near], turning[near], test[near])
    report["probe_direction"] = probe(X[near & turning], lab[near & turning, 0, 3] > 0, test[near & turning])
    for k in ("probe_gate", "probe_direction"):
        r = report[k]
        print(f"  {k}: {r['frames']} frames, held-out accuracy {r['held_out_accuracy']:.0%} "
              f"(majority class {r['majority_rate']:.0%})")

    report["release"] = {}
    for fam in ("place", "relative", "stack"):
        rs = [r for r in release if r["family"] == fam]
        if model.cfg.head == "discrete":
            out = {"frames": len(rs), "argmax_opens": float(np.mean([r["argmax"] < 0 for r in rs])),
                   "mean_opens": float(np.mean([r["mean"] < 0 for r in rs])),
                   "sample_opens": float(np.mean([r["p_open"] for r in rs]))}
        else:
            out = {"frames": len(rs), "opens": float(np.mean([r["value"] < 0 for r in rs])),
                   "mean_value": float(np.mean([r["value"] for r in rs]))}
        report["release"][fam] = out
        print(f"  release ({fam:8s}): " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                                   for k, v in out.items()))

    if holding:
        h = np.concatenate(holding)
        report["holding"] = {"frames": int(len(h)), "mean_p_open": float(h.mean()),
                             "p_open_99th_percentile": float(np.percentile(h, 99)),
                             "share_above_0.05": float((h > 0.05).mean())}
        print(f"  holding: {len(h)} frames, probability a sample opens: mean {h.mean():.4f}, "
              f"99th percentile {np.percentile(h, 99):.3f}, above 0.05 on {100 * (h > 0.05).mean():.1f}% of frames")

    if model.cfg.head == "continuous":
        w0, b0 = model.out.weight[3].detach().float(), model.out.bias[3].detach().float()
        Hte = H[test][:, 0].cuda().float()
        report["refit"] = {"original": yaw_stats((Hte @ w0 + b0).clamp(-1, 1).cpu().numpy(), lab[test, 0, 3])}
        for loss in ("l1", "mse"):
            w, b = refit(H, lab, test, w0, b0, loss)
            report["refit"][loss] = yaw_stats((Hte @ w + b).clamp(-1, 1).cpu().numpy(), lab[test, 0, 3])
            sd = {k: v.clone() for k, v in ck["model"].items()}
            sd["out.weight"][3], sd["out.bias"][3] = w.to(sd["out.weight"].dtype), b.to(sd["out.bias"].dtype)
            torch.save(dict(ck, model=sd), ROOT / "checkpoints" / f"{tag}_refit_{loss}.pt")
        for k, r in report["refit"].items():
            print(f"  yaw row {k:8s}: on turn frames sign right {r['sign_right']:.0%}, mean |prediction| "
                  f"{r['mean_abs_on_turn_frames']:.2f}; elsewhere {r['mean_abs_elsewhere']:.3f}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"wrist_{tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
