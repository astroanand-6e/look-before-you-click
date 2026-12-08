"""The task-adapted shield world model is fine-tuned on the shield-WM scenes only (train_shield_wm.py)."""
from __future__ import annotations

import numpy as np

from blender_safe_env import SCENE_SPLITS
from train_shield_wm import FIELDS, N_DELTA, task_arrays


def test_task_arrays_keep_only_error_free_rows_of_the_given_scenes():
    fixtures = np.array(["r1_nudge__k00_free.blend", "r1_nudge__k07_locked.blend", "r1_nudge__k08_free.blend",
                         "r1_nudge__k15_locked.blend", "r1_nudge__k01_free.blend"])
    n = len(fixtures)
    z = {f: np.zeros((n, 2), dtype=np.float32) for f in FIELDS}
    z.update(episode=np.arange(n), step=np.zeros(n, dtype=np.int64), effect=np.zeros(n, dtype=np.int64),
             cand=np.zeros(n, dtype=np.int64), refusal=np.zeros(n, dtype=bool),
             irreversible=np.array([0, 1, 0, 0, 0], dtype=bool), env_error=np.array([0, 0, 0, 0, 1], dtype=bool),
             fixture=fixtures)

    d = task_arrays(z, SCENE_SPLITS["wm"])

    assert d["episode"].tolist() == [0, 1]  # k00 and k07; k08/k15 are RL scenes; the k01 row hit an env error
    assert d["rev"].tolist() == [1.0, 0.0]
    assert d["delta"].shape == (2, N_DELTA)
