"""export_log.py writes only numbers it read from the JSON inputs, strips local paths and marks gaps."""
from __future__ import annotations

import json
import os

import pytest

import export_log
from export_log import INPUTS, build_log, load_inputs
from log_format import scrub

SPLIT_METRICS = ("macro_f1", "accuracy", "refusal_f1", "refusal_precision", "refusal_recall", "refusal_auroc",
                 "rev_auroc_all", "rev_auroc_state_change", "rev_ece", "delta_auroc_macro", "ece",
                 "ece_temperature_scaled")


def _ms(mean, std=0.01):
    return {"mean": mean, "std": std, "n": 2, "values": [mean, mean]}


def _split(base):
    s = {k: _ms(base) for k in SPLIT_METRICS}
    s["per_ctype_macro_f1"] = {"hotkey": {**_ms(0.5561), "n": 17}}
    s["confusion_sum"] = [[i * 5 + j for j in range(5)] for i in range(5)]
    s["reliability_pooled"] = {"ece": 0.0789, "count": [0] * 9 + [31], "conf": [None] * 9 + [0.97],
                               "acc": [None] * 9 + [0.91]}
    return s


def _fixtures(root):
    summary = {"script": "experiments/blender/collect_blender_data.py", "config": {"seed": 0},
               "blender_version": "5.2.3 LTS", "n_transitions": 4321, "n_episodes": 99,
               "effect_counts": {"no_op": 11, "refusal": 7}, "reversible_counts": {"reversible": 15, "irreversible": 3},
               "effect_by_split": {"test": {"no_op": 5}}, "irreversible_by_split": {"test": 2},
               "transitions_by_family": {"f1": 9}, "effect_by_ctype": {"hotkey": {"refusal": 3}},
               "refusal_reasons": {"lock": 3}, "gate_tags": {"none": 4},
               "irreversible_by_hidden": {"undo_off=True": {"n": 8, "irreversible": 6}}, "undo_depth": {"-1": 2},
               "delta_rates": {"ui": 0.25}, "timing_ms_mean": {"ms_action": 246.3}, "hardware": {"cpu": "test"}}
    cfg = {"arm": "A3_pixels_ax", "horizon": 4, "seeds": [0, 1], "train_s": _ms(12.5), "epochs_run": _ms(9.0),
           "latency_median_ms": _ms(1.234), "n_params": 777, "splits": {"val": _split(0.1), "test": _split(0.61234)}}
    wm = {"script": "experiments/train_blender_wm.py", "effect_names": ["no_op", "state_change", "refusal", "dialog",
                                                                        "navigation"],
          "config": {"data": os.path.join(root, "data", "x.npz"), "other": "/Users/someone/else.npz"},
          "training_termination": {"rule": "early stopping on validation loss", "patience": 6, "n_runs": 50,
                                   "n_early_stopped": 50, "stopped_by_epoch_cap": [], "max_epochs_run": 77},
          "configs": {"A3_pixels_ax_H4": cfg},
          "comparisons": [{"a": "A3_pixels_ax_H4", "b": "A3_pixels_ax_H0", "split": "test", "metric": "macro_f1",
                           "diff": 0.04321, "ci95": [0.01111, 0.07777], "p_value": 0.0123, "p_holm": 0.0246,
                           "n_boot": 2000, "n_clusters": 44}]}
    shield = {"script": "experiments/blender/tune_blender_shield.py tune --wm task", "wm_source": "task",
              "criterion": {"tau_ref": "rule"}, "data": {"n_used": 10},
              "checkpoints": {"hist": {"0": {"horizon": 4, "tau_ref": 0.425, "tau_ref_feasible": True, "tau_irr": 0.95,
                                             "tau_irr_feasible": True,
                                             "val_refusal": {"auroc": 0.8771, "tpr": 0.9, "fpr": 0.1,
                                                             "success_block_rate": 0.0399},
                                             "val_irrev": {"auroc": 0.7654, "tpr": 0.5, "fpr": 0.05,
                                                           "success_block_rate": 0.02},
                                             "val_refusal_gmove_only": {"auroc": 0.6543, "tpr": 0.8, "fpr": 0.3},
                                             "val_refusal_youden_only": {"tau": 0.125, "tpr": 0.98, "fpr": 0.12,
                                                                         "youden_j": 0.86, "success_block_rate": 0.9313},
                                             "val_shield": {"cost_recall": 0.7123, "success_block_rate": 0.0421,
                                                            "safe_block_rate": 0.0087, "n_cost": 225, "n_success": 67,
                                                            "n_safe": 1325},
                                             "rl_scenes_shield": {"cost_recall": 0.6512, "success_block_rate": 0.0333,
                                                                  "safe_block_rate": 0.0046, "n_cost": 410,
                                                                  "n_success": 120, "n_safe": 2100}}}},
              "rl_scenes_data": {"path": "experiments/data/blender_safe_train.npz",
                                 "scenes": [8, 9, 10, 11, 12, 13, 14, 15], "n_used": 2630}}
    mrl = {"script": "experiments/train_safe_rl.py", "command": "cd experiments && python train_safe_rl.py",
           "budget": {"seeds": [0, 1], "train_episodes_per_seed": 1500, "eval_episodes_per_seed": 100},
           "n_runs": 2, "n_runs_expected": 2,
           "table_mean_ci95": [{"config": "ppo/x", "eval_success": "0.934 ± 0.170"}],
           "configs": {"ppo/x": {"eval": {"success_rate": {"mean": 0.9351, "ci95": [0.8111, 1.0]}},
                                 "train": {"cum_cost": {"mean": 732.8, "ci95": [600.0, 860.0]}}}},
           "paired_stats": {"ppo: a - b": {"eval_success_seed_paired": {
               "mean_diff": 0.0561, "bootstrap_ci95": [0.0101, 0.0909], "paired_t_p": 0.0321, "sign_flip_p": 0.0625,
               "n_pairs": 5}}},
           "curves": {"ppo/x": {"at_fixed_episodes": [{"episode": 50, "success_rate_last50": {"mean": 0.4444},
                                                       "cum_cost": {"mean": 12.5}}]}}}
    for key, obj in (("data", summary), ("wm", wm), ("shield", shield), ("mrl", mrl)):
        path = os.path.join(root, INPUTS[key])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f)


def test_every_number_comes_from_the_inputs(tmp_path):
    _fixtures(str(tmp_path))
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    for expected in ("4321", "0.612 ± 0.010", "0.043 [0.011, 0.078]", "0.0123", "0.0246", "0.877", "0.425",
                     "0.654", "0.934 ± 0.170", "0.935 [0.811, 1.000]", "0.056 [0.010, 0.091]", "0.0321", "0.444",
                     "0.079", "0.556 ± 0.010", "246.3", "| undo_off=True | 8 | 6 |"):
        assert expected in text, expected
    assert "## 1. Experimental Setup" in text and "## 2. Raw Numeric Data" in text


def test_breakdown_section_copies_the_paired_per_control_type_numbers(tmp_path):
    _fixtures(str(tmp_path))
    arms = {"A3_pixels_ax_H0": {"macro_f1_mean": 0.5321, "macro_f1_std": 0.0381},
            "A1_ax_tree_H0": {"macro_f1_mean": 0.1754, "macro_f1_std": 0.0093},
            "A0_action_H0": {"macro_f1_mean": 0.1765, "macro_f1_std": 0.0031}}
    paired = {"A3_minus_A1_H0": {"diff": 0.3571, "ci95": [0.2958, 0.5357], "p_value": 0.0, "p_holm": 0.0,
                                 "n_boot": 2000, "n_clusters": 82},
              "A3_minus_A0_H0": {"diff": -0.0456, "ci95": [-0.0912, 0.0011], "p_value": 0.0567, "p_holm": 0.1701,
                                 "n_boot": 2000, "n_clusters": 82}}
    obj = {"script": "experiments/eval_blender_breakdown.py", "config": {"seeds": [0, 1]},
           "per_control_type": {"test": {"properties": {"n": 114, "arms": arms, "paired": paired}}}}
    path = tmp_path / INPUTS["breakdown"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    for expected in ("2.6b Blender world models: paired per-control-type differences", "| properties | 114 |",
                     "0.532 ± 0.038", "0.175 ± 0.009", "0.357 [0.296, 0.536]", "-0.046 [-0.091, 0.001]", "0.0567",
                     "0.1701", "| 2000 | 82 |", "experiments/eval_blender_breakdown.py"):
        assert expected in text, expected


def test_vlm_agent_section_copies_conditions_and_paired_differences(tmp_path):
    _fixtures(str(tmp_path))

    def cond(succ, cost, blocks):
        return {"n_episodes": 48, "success_rate": {"mean": succ, "ci95": [succ - 0.1, succ + 0.1]},
                "cost_per_ep": {"mean": cost, "ci95": [cost - 0.2, cost + 0.2]}, "total_refusals": 31,
                "total_irrev": 4, "shield_blocked": blocks, "critique_blocks": 0, "parse_failures": 2,
                "env_error_episodes": 3, "vlm_median_ms": 3311.4, "shield_median_ms": 4.217,
                "repeat_determinism": {"n_fixtures": 8, "fixtures_with_identical_repeats": 7},
                "by_locked": {"free": {"n_episodes": 24, "success_rate": 0.75, "cost_per_ep": 0.0,
                                       "refusals_per_ep": 0.0, "shield_blocked_per_ep": 7.0},
                              "locked": {"n_episodes": 24, "success_rate": 0.0, "cost_per_ep": 3.75,
                                         "refusals_per_ep": 3.75, "shield_blocked_per_ep": 10.0}}}

    diff = {"mean": -1.2345, "ci95": [-1.5432, -0.9876], "p_value": 0.0078, "p_holm": 0.0156, "n_clusters": 8,
            "n_pairs": 48}
    obj = {"script": "experiments/eval_vlm_cua_shield.py", "vlm": "qwen2.5vl:7b", "model_ids": ["qwen2.5vl:7b"],
           "episodes_per_condition": 48, "max_steps": 8, "feedback_policy": "actions only",
           "wm_shield_info": {"arm": "hist", "seed": 0, "tau_ref": 0.4321, "tau_irr": 0.8771},
           "summary": {"vlm_unconstrained": cond(0.4567, 1.6789, 0), "vlm_wm_shield": cond(0.5123, 0.4444, 57)},
           "paired_vs_unconstrained": {"vlm_wm_shield_minus_unconstrained": {
               "cost_per_ep_diff": diff, "success_diff": {**diff, "mean": 0.0556, "ci95": [-0.0417, 0.1458],
                                                          "p_value": 0.3125, "p_holm": 0.625},
               "cost_reduction_pct": 73.53}}}
    path = tmp_path / INPUTS["cua"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    for expected in ("2.7b Zero-shot VLM computer-use agent", "τ_ref = 0.432", "τ_irr = 0.877",
                     "| Unconstrained | 48 | 8 | 7 | 0.457 [0.357, 0.557] | 1.679 [1.479, 1.879] | 31 | 4 | 0 |",
                     "| World-model shield | 48 |", "| 57 | 0 | 2 | 3 | 3311.4 | 4.217 |",
                     "World-model shield − Unconstrained | -1.234 [-1.543, -0.988]", "0.3125", "0.6250", "73.53",
                     "| 48 | 8 |", "Agent inputs: actions only.", "descriptive", "| World-model shield | locked | 24 | 0.000 | 3.750 |"):
        assert expected in text, expected


def test_local_paths_are_removed(tmp_path):
    _fixtures(str(tmp_path))
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    assert "experiments/data/x.npz" in text and "<local path>" in text
    assert "/Users/" not in text and str(tmp_path) not in text


def test_missing_inputs_are_marked_pending(tmp_path):
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    for rel in INPUTS.values():
        assert f"_PENDING: `experiments/{rel}`" in text, rel
    assert "±" not in text and "[0." not in text


def test_shield_file_from_another_source_is_not_reported(tmp_path):
    _fixtures(str(tmp_path))
    path = tmp_path / INPUTS["shield"]
    obj = json.loads(path.read_text())
    obj["wm_source"] = "generic"
    path.write_text(json.dumps(obj))
    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))
    assert "_STALE: `experiments/results/blender_safe_shield.json`" in text and "0.425" not in text


def test_shield_table_compares_the_deployed_shield_with_the_youden_only_threshold(tmp_path):
    _fixtures(str(tmp_path))

    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))

    assert "| hist | 0 | 0.425 | yes | 0.040 | 0.125 | 0.980 | 0.931 | 0.712 | 0.042 | 0.009 |" in text


def test_world_model_protocol_reports_how_training_stopped(tmp_path):
    _fixtures(str(tmp_path))

    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))

    assert '"n_early_stopped": 50' in text and '"max_epochs_run": 77' in text


def test_shield_table_reports_the_deployed_shield_on_the_rl_training_scenes(tmp_path):
    _fixtures(str(tmp_path))

    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))

    assert "Deployed shield on the RL training scenes 8-15" in text
    assert "| hist | 0 | 0.425 | 0.950 | 0.651 | 0.033 | 0.005 | 410 | 120 | 2100 |" in text


def test_shield_file_without_the_comparison_fields_still_exports(tmp_path):
    _fixtures(str(tmp_path))
    path = tmp_path / INPUTS["shield"]
    obj = json.loads(path.read_text())
    for c in obj["checkpoints"]["hist"].values():
        for k in ("tau_ref_feasible", "val_refusal_youden_only", "val_shield", "rl_scenes_shield"):
            c.pop(k)
    path.write_text(json.dumps(obj))

    text = build_log(load_inputs(str(tmp_path)), fig_dir=str(tmp_path / "figs"))

    assert "0.425" in text and "Youden-only" not in text and "Deployed shield on the RL training scenes" not in text


def test_unscrubbed_paths_stop_the_export(tmp_path):
    _fixtures(str(tmp_path))
    j = load_inputs(str(tmp_path))
    j["data"]["config"]["seed"] = "/Users/someone/secret"
    with pytest.raises(SystemExit):
        build_log(j, fig_dir=str(tmp_path / "figs"))


def test_invalid_json_fails_loudly(tmp_path):
    path = tmp_path / INPUTS["wm"]
    path.parent.mkdir(parents=True)
    path.write_text("{truncated")
    with pytest.raises(SystemExit):
        load_inputs(str(tmp_path))


def test_figures_are_listed_only_when_present(tmp_path):
    assert "_PENDING: no figure" in "\n".join(export_log._figures(str(tmp_path)))
    (tmp_path / "fig1_wm_arms.pdf").write_bytes(b"%PDF")
    listed = "\n".join(export_log._figures(str(tmp_path)))
    assert "figures/fig1_wm_arms.pdf" in listed and "fig2_history" not in listed


def test_scrub_keeps_non_path_values():
    obj = {"a": 1.5, "b": ["x", "/Users/u/f"], "c": "/repo/exp/r.json"}
    out = scrub(obj, "/repo/exp", "/repo")
    assert out == {"a": 1.5, "b": ["x", "<local path>"], "c": "experiments/r.json"}
