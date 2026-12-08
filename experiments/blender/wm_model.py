"""Action-conditioned GUI world model f(o_t, a_t, h_t) -> (effect, P(reversible), Delta-s).

Observation arms (what the model may look at, besides the action encoding):
  A0_action     nothing (action-only control: how much the action alone predicts)
  A1_ax_tree    12 derived macOS accessibility numbers (all Blender exposes)
  A2_pixels     128x128 screenshot + 32x32 full-resolution patch at the pointer
  A3_pixels_ax  A2 + A1
  A4_oracle     53 exact pre-action oracle features incl. hidden gates (reference)

Pixel arms are action-conditioned twice: through the action vector and by
sampling the CNN feature map at the gesture's start and end points. With
history H > 0, the previous H (observation, action) pairs of the episode are
encoded by the *same* observation encoder and summarised by a GRU.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

N_EFFECT, N_DELTA = 5, 8
PIXEL_ARMS = {"A2_pixels", "A3_pixels_ax"}
AX_ARMS = {"A1_ax_tree", "A3_pixels_ax"}
ORACLE_ARMS = {"A4_oracle"}


def _conv(cin: int, cout: int, k: int, s: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.GroupNorm(8, cout), nn.GELU())


class FrameEncoder(nn.Module):
    """Screenshot + pointer patch -> global, point-sampled and patch features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(_conv(3, 32, 5, 2), _conv(32, 64, 3, 2), _conv(64, 64, 3, 2), _conv(64, 128, 3, 2))
        self.patch = nn.Sequential(_conv(3, 32, 3, 2), _conv(32, 64, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = 128 + 2 * 128 + 64

    def forward(self, img: torch.Tensor, patch: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        fmap = self.net(img.float() / 255.0)                               # B,128,8,8
        pts = torch.stack([act[:, 0:2], act[:, 2:4]], dim=1) * 2.0 - 1.0   # start/end in [-1, 1]
        point = F.grid_sample(fmap, pts.unsqueeze(1), align_corners=False)  # B,128,1,2
        return torch.cat([fmap.mean(dim=(2, 3)), point.flatten(1), self.patch(patch.float() / 255.0)], dim=1)


def _mlp(din: int, dout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(din, dout), nn.GELU(), nn.Linear(dout, dout), nn.GELU())


class ObsEncoder(nn.Module):
    def __init__(self, arm: str, act_dim: int, ax_dim: int, orc_dim: int):
        super().__init__()
        self.act = _mlp(act_dim, 64)
        self.frame = FrameEncoder() if arm in PIXEL_ARMS else None
        self.ax = _mlp(ax_dim, 32) if arm in AX_ARMS else None
        self.orc = _mlp(orc_dim, 128) if arm in ORACLE_ARMS else None
        self.out_dim = 64 + (self.frame.out_dim if self.frame else 0) + (32 if self.ax else 0) \
            + (128 if self.orc else 0)

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [self.act(x["act"])]
        if self.frame is not None:
            parts.append(self.frame(x["img"], x["patch"], x["act"]))
        if self.ax is not None:
            parts.append(self.ax(x["ax"]))
        if self.orc is not None:
            parts.append(self.orc(x["orc"]))
        return torch.cat(parts, dim=1)


class WorldModel(nn.Module):
    def __init__(self, arm: str, horizon: int, act_dim: int, ax_dim: int, orc_dim: int, hidden: int = 256):
        super().__init__()
        self.config = {"arm": arm, "horizon": horizon, "act_dim": act_dim, "ax_dim": ax_dim, "orc_dim": orc_dim,
                       "hidden": hidden}
        self.enc = ObsEncoder(arm, act_dim, ax_dim, orc_dim)
        d = self.enc.out_dim
        self.horizon = horizon
        if horizon > 0:
            self.hproj = nn.Sequential(nn.Linear(d + 1, 128), nn.GELU())
            self.gru = nn.GRU(128, 128, batch_first=True)
            d += 128
        self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden),
                                   nn.GELU())
        self.effect = nn.Linear(hidden, N_EFFECT)
        self.rev = nn.Linear(hidden, 1)
        self.delta = nn.Linear(hidden, N_DELTA)

    def forward(self, cur: Dict[str, torch.Tensor], hist: Optional[Dict[str, torch.Tensor]] = None,
                valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        z = self.enc(cur)
        if self.horizon > 0:
            if hist is None or valid is None:
                raise ValueError("history model called without history")
            b, h = valid.shape
            zh = self.enc({k: v.flatten(0, 1) for k, v in hist.items()}).view(b, h, -1)
            zh = self.hproj(torch.cat([zh * valid.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1))
            _, last = self.gru(zh)
            z = torch.cat([z, last[-1]], dim=1)
        t = self.trunk(z)
        return {"effect": self.effect(t), "rev": self.rev(t).squeeze(1), "delta": self.delta(t)}

    def score_candidates(self, cur: Dict[str, torch.Tensor], hist: Optional[Dict[str, torch.Tensor]] = None,
                         valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """K candidate actions in ONE state that share one history (1-step lookahead).

        ``cur`` holds K rows; ``hist`` holds (H, ...) rows and ``valid`` (H,). Equivalent to
        ``forward`` with the history repeated K times, but the history is encoded once."""
        z = self.enc(cur)
        if self.horizon > 0:
            if hist is None or valid is None:
                raise ValueError("history model called without history")
            zh = self.enc(hist)
            zh = self.hproj(torch.cat([zh * valid.unsqueeze(-1), valid.unsqueeze(-1)], dim=-1))
            _, last = self.gru(zh.unsqueeze(0))
            z = torch.cat([z, last[-1].expand(z.shape[0], -1)], dim=1)
        t = self.trunk(z)
        return {"effect": self.effect(t), "rev": self.rev(t).squeeze(1), "delta": self.delta(t)}

    def save(self, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), **(extra or {})}, path)

    @classmethod
    def from_checkpoint(cls, path: str, device: torch.device) -> "WorldModel":
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck["config"]
        model = cls(cfg["arm"], cfg["horizon"], cfg["act_dim"], cfg["ax_dim"], cfg["orc_dim"], cfg["hidden"])
        model.load_state_dict(ck["state_dict"])
        model.temperature = float(ck.get("temperature", 1.0))
        return model.to(device).eval()
