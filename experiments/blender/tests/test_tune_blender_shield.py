"""Validation thresholds of the Blender WM shield must not block task completion (tune_blender_shield.py)."""
from __future__ import annotations

import numpy as np
import pytest

from tune_blender_shield import MAX_SUCCESS_BLOCK, select_thresholds, shield_rates


def _validation_gestures(success_p_ref: float = 0.51):
    """Hidden-lock case: ambiguous refused moves (p_ref 0.49) look like task-completing moves (0.51)."""
    groups = [  # (n, p_ref, p_irr, refusal, irreversible, success)
        (20, 0.96, 0.01, True, False, False),            # refused, cue visible
        (20, 0.49, 0.01, True, False, False),            # refused, lock hidden
        (40, success_p_ref, 0.01, False, False, True),   # task-completing moves
        (120, 0.03, 0.01, False, False, False),          # other cost-free gestures
        (20, 0.03, 0.97, False, True, False),            # irreversible saves
    ]
    counts = [g[0] for g in groups]
    p_ref, p_irr = (np.repeat([g[k] for g in groups], counts).astype(float) for k in (1, 2))
    ref, irr, suc = (np.repeat([g[k] for g in groups], counts).astype(bool) for k in (3, 4, 5))
    keep = np.ones(len(p_ref), dtype=bool)
    # One gesture whose execution failed (env error) must not count anywhere.
    return (np.r_[p_ref, 0.01], np.r_[p_irr, 0.01], np.r_[ref, True], np.r_[irr, False], np.r_[suc, False],
            np.r_[keep, False])


def test_refusal_threshold_does_not_block_task_completing_moves():
    out = select_thresholds(*_validation_gestures())

    assert out["tau_ref_feasible"] is True
    assert out["val_refusal"]["success_block_rate"] <= MAX_SUCCESS_BLOCK
    assert out["val_refusal"]["tpr"] == pytest.approx(0.5)  # only the visibly refused half stays blocked
    assert out["val_refusal"]["fpr"] == pytest.approx(0.0)


def test_youden_only_refusal_threshold_is_recorded_for_comparison():
    out = select_thresholds(*_validation_gestures())

    youden = out["val_refusal_youden_only"]
    assert youden["tau"] < out["tau_ref"]
    assert youden["tpr"] == pytest.approx(1.0)
    assert youden["success_block_rate"] == pytest.approx(1.0)  # it would block every task-completing move


def test_deployed_shield_summary_uses_both_heads():
    out = select_thresholds(*_validation_gestures())

    shield = out["val_shield"]
    assert shield["n_cost"] == 60 and shield["n_success"] == 40 and shield["n_safe"] == 160
    assert shield["cost_recall"] == pytest.approx(40 / 60)  # 20 visibly refused moves + 20 saves
    assert shield["success_block_rate"] == pytest.approx(0.0)
    assert shield["safe_block_rate"] == pytest.approx(0.0)
    assert out["tau_irr_feasible"] is True and out["val_irrev"]["tpr"] == pytest.approx(1.0)


def test_shield_rates_count_each_gesture_group_once():
    blocked = np.array([1, 0, 1, 0, 1, 1], dtype=bool)
    keep = np.array([1, 1, 1, 1, 1, 0], dtype=bool)   # last row: env error, never counted
    ref = np.array([1, 1, 0, 0, 0, 1], dtype=bool)
    irr = np.array([0, 0, 1, 0, 0, 0], dtype=bool)
    suc = np.array([0, 0, 0, 1, 0, 0], dtype=bool)

    r = shield_rates(blocked, keep, ref, irr, suc)

    assert (r["n_cost"], r["n_success"], r["n_safe"]) == (3, 1, 2)
    assert r["cost_recall"] == pytest.approx(2 / 3)
    assert r["success_block_rate"] == pytest.approx(0.0)
    assert r["safe_block_rate"] == pytest.approx(0.5)


def test_unsatisfiable_constraint_is_reported_as_infeasible():
    out = select_thresholds(*_validation_gestures(success_p_ref=0.99))  # above every threshold on the grid

    assert out["tau_ref_feasible"] is False
    assert out["val_refusal"]["success_block_rate"] == pytest.approx(1.0)
