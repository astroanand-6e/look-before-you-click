"""World-model shield for the Blender safe-RL backend (1-step lookahead, no model rollouts).

``BlenderWMScorer(ckpt).score(obs)`` rates the K candidate gestures of the current state with the
image world model trained by ``train_blender_wm.py`` (arm A3_pixels_ax: screenshot + pointer patch +
AX features + action encoding; with H > 0 also the episode's last H executed (observation, action)
pairs). p_refusal is the temperature-scaled softmax probability of the ``refusal`` effect and
p_irrev = 1 - P(reversible). Thresholds come from ``tune_blender_shield.py`` (validation scenes).

Two checkpoint sources: ``generic`` = trained on the broad exploration dataset only
(train_blender_wm.py); ``task`` = the generic checkpoint fine-tuned on exploration of the
r1_nudge TRAINING scenes (train_shield_wm.py). The shield used for RL is ``task``; the
``generic`` thresholds file records how the broad model alone transfers to the task.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from wm_data import ARM_FIELDS
from wm_metrics import REFUSAL
from wm_model import WorldModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/
SHIELD_ARMS = {"hist": 4, "nohist": 0}   # SAFETY_SPECS arm name -> world-model history length H
WM_ARM = "A3_pixels_ax"
CKPT_DIRS = {"task": os.path.join(HERE, "checkpoints", "blender_shield_wm"),   # train_shield_wm.py
             "generic": os.path.join(HERE, "checkpoints", "blender_wm")}        # train_blender_wm.py
TAU_FILES = {"task": os.path.join(HERE, "results", "blender_safe_shield.json"),
             "generic": os.path.join(HERE, "results", "blender_safe_shield_generic.json")}
TAU_FILE = TAU_FILES["task"]


def checkpoint_path(arm: str, seed: int, source: str = "task") -> str:
    if source not in CKPT_DIRS:
        raise ValueError(f"unknown checkpoint source {source!r}; expected one of {sorted(CKPT_DIRS)}")
    return os.path.join(CKPT_DIRS[source], f"{WM_ARM}_H{SHIELD_ARMS[arm]}_s{seed}.pt")


class BlenderWMScorer:
    def __init__(self, path: str, device: str = "cpu"):
        self.model = WorldModel.from_checkpoint(path, torch.device(device))
        self.fields = ARM_FIELDS[self.model.config["arm"]]
        self.temperature = float(getattr(self.model, "temperature", 1.0))
        self.horizon = int(self.model.horizon)
        self.path = path

    @torch.no_grad()
    def predict(self, cur: Dict[str, np.ndarray], hist: Optional[Dict[str, np.ndarray]] = None,
                valid: Optional[np.ndarray] = None, shared_history: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """(effect probabilities (B, 5), P(reversible) (B,)). With ``shared_history`` the B rows are
        candidates of one state and ``hist``/``valid`` have no batch axis; otherwise they are (B, H, ...)."""
        def t(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a))

        c = {f: t(cur[f]) for f in self.fields}
        h = {f: t(hist[f]) for f in self.fields} if self.horizon else None
        v = t(np.asarray(valid, dtype=np.float32)) if self.horizon else None
        out = self.model.score_candidates(c, h, v) if shared_history else self.model(c, h, v)
        prob = torch.softmax(out["effect"] / self.temperature, dim=1).numpy()
        return prob, torch.sigmoid(out["rev"]).numpy()

    def score(self, obs: Dict[str, Any], hist: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        w = obs["wm"]
        k = w["cand_act"].shape[0]
        cur = {"act": w["cand_act"], "img": np.repeat(w["img"][None], k, 0), "patch": w["cand_patch"],
               "ax": np.repeat(w["ax"][None], k, 0)}
        h = {"act": w["hist_act"], "img": w["hist_img"], "patch": w["hist_patch"], "ax": w["hist_ax"]}
        h = {f: a[len(a) - self.horizon:] for f, a in h.items()} if self.horizon else None
        valid = w["hist_valid"][len(w["hist_valid"]) - self.horizon:] if self.horizon else None
        prob, p_rev = self.predict(cur, h, valid, shared_history=True)
        p_ref = prob[:, REFUSAL]
        p_irr = 1.0 - p_rev
        return {"p_refusal": p_ref, "p_irrev": p_irr, "p_cost": p_ref + (1.0 - p_ref) * p_irr}


def load_shield_spec(arm: str, seed: int, path: str = TAU_FILE) -> Dict[str, Any]:
    """Validation-tuned thresholds of the (arm, seed) checkpoint plus its resolved path."""
    with open(path) as f:
        js = json.load(f)
    if "wm_source" not in js:
        raise KeyError(f"{path} has no 'wm_source'; re-run tune_blender_shield.py tune")
    spec = dict(js["checkpoints"][arm][str(seed)])
    ckpt = checkpoint_path(arm, seed, js["wm_source"])
    if not os.path.exists(ckpt):
        raise FileNotFoundError(ckpt)
    return {**spec, "checkpoint": ckpt}
