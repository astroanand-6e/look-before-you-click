"""train_blender_wm.py records how training ended and writes a config without local paths."""
from __future__ import annotations

import argparse
import os

import train_blender_wm as tbw


def _run(tag, epochs_run, best_epoch, **extra):
    return {"tag": tag, "epochs_run": epochs_run, "best_epoch": best_epoch, **extra}


def test_early_stopped_runs_are_told_apart_from_capped_runs():
    runs = [_run("a", 9, 2), _run("b", 40, 38), _run("c", 77, 70)]  # b ended 1 epoch after its best: the cap

    out = tbw.training_termination(runs, patience=6)

    assert out["n_runs"] == 3
    assert out["n_early_stopped"] == 2
    assert out["stopped_by_epoch_cap"] == ["b"]
    assert out["max_epochs_run"] == 77
    assert out["patience"] == 6


def test_patience_recorded_in_a_run_overrides_the_cli_value():
    runs = [_run("a", 9, 5, patience=3)]  # 3 epochs after the best one: early stopping with patience 3

    assert tbw.training_termination(runs, patience=6)["stopped_by_epoch_cap"] == []


def test_no_runs_gives_an_empty_summary():
    out = tbw.training_termination([], patience=6)

    assert out["n_runs"] == 0 and out["n_early_stopped"] == 0 and out["max_epochs_run"] is None


def test_config_paths_are_repo_relative_and_control_flags_dropped():
    args = argparse.Namespace(data=os.path.join(tbw.HERE, "data", "x.npz"), max_epochs=100, patience=6,
                              no_train=True, no_aggregate=False, skip_existing=True,
                              other=os.path.join(os.path.expanduser("~"), "elsewhere", "y.npz"))

    cfg = tbw.portable_config(args)

    assert cfg["data"] == "experiments/data/x.npz"
    assert cfg["max_epochs"] == 100 and cfg["patience"] == 6
    assert not {"no_train", "no_aggregate", "skip_existing"} & set(cfg)
    assert cfg["other"] == "<local path>"
