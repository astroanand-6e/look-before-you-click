"""safe_rl_report.py: the Blender report carries the shield's thresholds and its validation rates."""
from __future__ import annotations

import safe_rl_report as srr


def test_blender_shield_summary_keeps_thresholds_and_deployed_shield_rates():
    checkpoints = {"hist": {"0": {
        "path": "experiments/checkpoints/x.pt", "temperature": 1.6, "horizon": 4,
        "tau_ref": 0.55, "tau_ref_feasible": True, "tau_irr": 0.85, "tau_irr_feasible": True,
        "val_refusal": {"tpr": 0.46}, "val_irrev": {"tpr": 1.0}, "val_refusal_gmove_only": {"tpr": 0.4},
        "val_refusal_youden_only": {"tau": 0.05, "success_block_rate": 0.91},
        "val_shield": {"cost_recall": 0.7, "success_block_rate": 0.04, "safe_block_rate": 0.0}}}}

    out = srr.shield_per_seed(checkpoints)["hist"]["0"]

    assert out["tau_ref"] == 0.55 and out["tau_ref_feasible"] is True and out["horizon"] == 4
    assert out["val_refusal_youden_only"]["success_block_rate"] == 0.91
    assert out["val_shield"]["success_block_rate"] == 0.04
    assert "temperature" not in out
