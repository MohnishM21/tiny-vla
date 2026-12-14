"""TinyVLA: one transformer over image patches, instruction words and the arm's state.

    front camera 96x96 --conv stem--> 12x12 = 144 tokens
    wrist camera 64x64 --conv stem-->  8x8  =  64 tokens
    instruction (word level, <= 16)  -->        16 tokens
    proprioception                   -->         1 token
    "where" query                    -->         1 token   --> where the target and the goal are
    action queries                   -->         K tokens  --> head --> K future actions

Everything is trained from scratch; no pretrained vision or language weights.
Two action heads:
    continuous   K x 5 values, L1 loss (as in action-chunking transformers)
    discrete     K x 5 x 256 bins, cross-entropy (as in RT-style action tokens)

Grounding (``ground=True``): halfway up the stack the "where" token points at the front-camera
patch holding the object the instruction names and at the patch holding its goal (a softmax
over the 12 x 12 patches, trained with cross-entropy), and those two probability maps are
added back onto the patch tokens as learned "target" and "goal" marks, so the upper layers see
the image with both places highlighted. At the top, the same token also regresses the two
table positions. Without this, behaviour cloning learns to ignore the instruction (README).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tasks import vocabulary, words

MAX_WORDS = 16
GRID = 12                   # front camera patches per side
PROPRIO_SCALE = torch.tensor([0.25, 0.25, 0.15, 1.0, 1.0, 1.0])
PROPRIO_SHIFT = torch.tensor([0.0, 0.0, 0.12, 0.0, 0.0, 0.5])
WHERE_SHIFT = (0.0, 0.05)   # table positions are predicted as (xy - shift) / scale
WHERE_SCALE = 0.1
VOCAB = vocabulary()
WORD_ID = {w: i for i, w in enumerate(VOCAB)}


def tokenize(text: str) -> list[int]:
    ids = [WORD_ID.get(w, WORD_ID["<unk>"]) for w in words(text.lower())][:MAX_WORDS]
    return ids + [0] * (MAX_WORDS - len(ids))


@dataclass
class Config:
    d: int = 256
    layers: int = 6
    heads: int = 8
    chunk: int = 8
    head: str = "continuous"   # or "discrete"
    bins: int = 256
    wrist: bool = True
    dropout: float = 0.1
    ground: bool = True        # auxiliary "where" token


def _block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class Block(nn.Module):
    """Pre-norm transformer block on PyTorch's fused attention kernel."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=drop)
        x = x + F.dropout(self.proj(y.transpose(1, 2).reshape(B, N, d)), drop, self.training)
        return x + F.dropout(self.mlp(self.n2(x)), drop, self.training)


class Stem(nn.Module):
    """Three stride-2 stages: 96 -> 12 or 64 -> 8, one token per 8x8 pixel cell."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(_block(3, 32, 1), _block(32, 64, 2), _block(64, 64, 1),
                                 _block(64, 128, 2), _block(128, 128, 1), nn.Conv2d(128, d, 3, 2, 1))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.net(img).flatten(2).transpose(1, 2)


class TinyVLA(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.front = Stem(d)
        self.front_pos = nn.Parameter(torch.zeros(1, 144, d))
        if cfg.wrist:
            self.wrist = Stem(d)
            self.wrist_pos = nn.Parameter(torch.zeros(1, 64, d))
        self.word = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.word_pos = nn.Parameter(torch.zeros(1, MAX_WORDS, d))
        self.proprio = nn.Linear(6, d)
        self.queries = nn.Parameter(torch.zeros(1, cfg.chunk, d))
        if cfg.ground:
            self.where = nn.Parameter(torch.zeros(1, 1, d))
            self.where_out = nn.Linear(d, 4)
            self.point_norm = nn.LayerNorm(d)
            self.point = nn.Linear(d, 2 * d)
            self.mark = nn.Parameter(torch.zeros(2, d))
        self.kind = nn.Parameter(torch.zeros(5, d))       # front, wrist, words, proprio, queries
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.dropout) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        out = 5 * cfg.bins if cfg.head == "discrete" else 5
        self.out = nn.Linear(d, out)
        for p in (self.front_pos, self.word_pos, self.queries, self.kind):
            nn.init.normal_(p, std=0.02)
        if cfg.ground:
            nn.init.normal_(self.where, std=0.02)
            nn.init.normal_(self.mark, std=0.02)
        if cfg.wrist:
            nn.init.normal_(self.wrist_pos, std=0.02)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _image(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 (B, H, W, 3) -> normalized float (B, 3, H, W)."""
        return (x.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std

    def forward(self, front, wrist, proprio, tokens, where: bool = False):
        """Action-head output (B, K, 5) or (B, K, 5, bins). With ``where=True`` also the grounding
        outputs, ``{"xy": (B, 4) target and goal positions, scaled, "point": (B, 2, 144) logits}``
        (None for a model without grounding)."""
        B = front.shape[0]
        k = self.kind
        parts = [self.front(self._image(front)) + self.front_pos + k[0]]
        if self.cfg.wrist:
            parts.append(self.wrist(self._image(wrist)) + self.wrist_pos + k[1])
        parts.append(self.word(tokens) + self.word_pos + k[2])
        p = (proprio - PROPRIO_SHIFT.to(proprio)) / PROPRIO_SCALE.to(proprio)
        parts.append(self.proprio(p).unsqueeze(1) + k[3])
        if self.cfg.ground:
            parts.append(self.where.expand(B, -1, -1))
        parts.append(self.queries.expand(B, -1, -1) + k[4])
        x = torch.cat(parts, 1)
        keep = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        start = 144 + (64 if self.cfg.wrist else 0)
        keep[:, start:start + MAX_WORDS] = tokens != 0      # padding words are never attended to
        keep = keep[:, None, None, :]
        n_front = GRID * GRID
        point = None
        for i, block in enumerate(self.blocks):
            x = block(x, keep)
            if self.cfg.ground and i == len(self.blocks) // 2 - 1:
                h = self.point_norm(x)
                q = self.point(h[:, -self.cfg.chunk - 1]).view(B, 2, -1)
                point = torch.einsum("bkd,bnd->bkn", q, h[:, :n_front]) / q.shape[-1] ** 0.5
                marks = torch.einsum("bkn,kd->bnd", point.float().softmax(-1).to(x.dtype), self.mark.to(x.dtype))
                x = torch.cat([x[:, :n_front] + marks, x[:, n_front:]], 1)
        x = self.norm(x)
        y = self.out(x[:, -self.cfg.chunk:])
        if self.cfg.head == "discrete":
            y = y.view(B, self.cfg.chunk, 5, self.cfg.bins)
        if not where:
            return y
        if not self.cfg.ground:
            return y, None
        return y, {"xy": self.where_out(x[:, -self.cfg.chunk - 1]), "point": point}

    # ---------------------------------------------------------------- loss and decoding
    def to_bins(self, a: torch.Tensor) -> torch.Tensor:
        return ((a.clamp(-1, 1) + 1) / 2 * (self.cfg.bins - 1)).round().long()

    def loss(self, out: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor, kind: str = "l1") -> torch.Tensor:
        """``actions`` (B, K, 5); ``mask`` (B, K) is 0 past the end of the episode. ``kind`` picks
        the continuous head's loss: "l1" (the conditional median) or "mse" (the conditional mean)."""
        if self.cfg.head == "discrete":
            ce = F.cross_entropy(out.flatten(0, 2), self.to_bins(actions).flatten(), reduction="none")
            per = ce.view(actions.shape).mean(-1)
        elif kind == "mse":
            per = (out - actions).square().mean(-1)
        else:
            per = (out - actions).abs().mean(-1)
        return (per * mask).sum() / mask.sum()

    @staticmethod
    def where_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """L1 on the scaled positions; ``mask`` (B, 4) switches off parts with no label."""
        return ((pred - target).abs() * mask).sum() / mask.sum().clamp(min=1.0)

    @staticmethod
    def point_loss(logits: torch.Tensor, patch: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Cross-entropy over the front patches for (target, goal); ``mask`` is the (B, 4) where mask."""
        m = mask[:, ::2]
        ce = F.cross_entropy(logits.float().flatten(0, 1), patch.flatten(), reduction="none").view_as(m)
        return (ce * m).sum() / m.sum().clamp(min=1.0)

    def decode(self, out: torch.Tensor, mode: str = "argmax") -> torch.Tensor:
        """Network output -> actions (B, K, 5) in [-1, 1]. A discrete head is decoded by its most
        likely bin ("argmax"), the probability-weighted mean of the bins ("mean"), or a sample
        ("sample"); a continuous head's output is used as it is."""
        if self.cfg.head != "discrete":
            return out.clamp(-1, 1)
        values = torch.linspace(-1, 1, self.cfg.bins, device=out.device)
        if mode == "mean":       # elementwise, so that autocast keeps it in float32
            return (out.float().softmax(-1) * values).sum(-1)
        if mode == "sample":
            p = out.float().softmax(-1)
            idx = torch.multinomial(p.reshape(-1, self.cfg.bins), 1).view(p.shape[:-1])
            return values[idx]
        return values[out.argmax(-1)]

    @torch.no_grad()
    def act(self, front, wrist, proprio, tokens) -> torch.Tensor:
        return self.decode(self(front, wrist, proprio, tokens))

    def config(self) -> dict:
        return asdict(self.cfg)
