"""Data access for the Blender world-model study: splits, history index, device batches.

Splits come from the collector (``split`` field): ``train``/``val``/``test`` are
episode-disjoint draws from the training families, ``heldout_gate`` holds the
unseen gate family and ``heldout_scene`` the unseen scene family. History steps
are the previous transitions *of the same episode*, so they never cross splits.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

FIT_SPLITS = ("train", "val")
EVAL_SPLITS = ("test", "heldout_gate", "heldout_scene")
ARM_FIELDS: Dict[str, Tuple[str, ...]] = {
    "A0_action": ("act",),
    "A1_ax_tree": ("act", "ax"),
    "A2_pixels": ("act", "img", "patch"),
    "A3_pixels_ax": ("act", "img", "patch", "ax"),
    "A4_oracle": ("act", "orc"),
}
ARMS = tuple(ARM_FIELDS)


def load_transitions(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def split_indices(d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {s: np.where(d["split"] == s)[0] for s in FIT_SPLITS + EVAL_SPLITS}


def history_index(episode: np.ndarray, step: np.ndarray, horizon: int) -> np.ndarray:
    """(N, horizon) indices of the previous transitions of the same episode, oldest first; -1 if absent."""
    pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(episode, step))}
    out = np.full((len(episode), horizon), -1, dtype=np.int64)
    for i, (e, s) in enumerate(zip(episode, step)):
        for k in range(horizon):
            out[i, k] = pos.get((int(e), int(s) - horizon + k), -1)
    return out


class DeviceData:
    """The arrays one arm needs, resident on the training device, plus targets."""

    def __init__(self, d: Dict[str, np.ndarray], fields: Sequence[str], horizon: int, device: torch.device):
        self.fields = tuple(fields)
        self.horizon = horizon
        self.x: Dict[str, torch.Tensor] = {}
        for f in self.fields:
            a = d[f]
            a = a if a.dtype == np.uint8 else a.astype(np.float32)
            self.x[f] = torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.effect = torch.from_numpy(d["effect"].astype(np.int64)).to(device)
        self.rev = torch.from_numpy(d["rev"].astype(np.float32)).to(device)
        self.delta = torch.from_numpy(d["delta"].astype(np.float32)).to(device)
        self.hist: Optional[torch.Tensor] = None
        if horizon:
            self.hist = torch.from_numpy(history_index(d["episode"], d["step"], horizon)).to(device)

    def batch(self, idx: torch.Tensor):
        cur = {f: self.x[f][idx] for f in self.fields}
        hist, valid = None, None
        if self.hist is not None:
            hi = self.hist[idx]
            valid = (hi >= 0).float()
            hi = hi.clamp(min=0)
            hist = {f: self.x[f][hi] for f in self.fields}
        target = {"effect": self.effect[idx], "rev": self.rev[idx], "delta": self.delta[idx]}
        return cur, hist, valid, target
