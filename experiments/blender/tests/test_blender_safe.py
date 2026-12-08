"""Unit tests for the Blender safe-RL backend's pure parts and the shield scorer (no Blender needed)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from blender_actions import ACTION_DIM
from blender_safe_env import (CANDIDATES, HIST_LEN, LOCK_IDX, MAX_CANDS, MOVE_IDX, SAVE_IDX, SCENE_SPLITS, STATE_DIM,
                              BlenderSafeEnv, candidate_actions, fixture_scene, fully_locked_selection,
                              make_blender_envs, oracle_safe, rows_in_scenes, state_features, task_success,
                              visible_state)
from blender_safe_wm import BlenderWMScorer
from conftest import make_obj, make_state
from wm_model import WorldModel

PROJ = [("Cone", 600.0, 700.0), ("Cube", 1000.0, 720.0), ("Sphere", 1500.0, 690.0)]


def scene(tab="SCENE", active="Cube", locked=False, sel=("Cube",), x=0.0):
    lock = [locked] * 3
    objs = [make_obj("Cone", selected="Cone" in sel), make_obj("Cube", selected="Cube" in sel, lock_loc=lock,
                                                                loc=[x, 0.0, 0.0]),
            make_obj("Sphere", selected="Sphere" in sel)]
    o = make_state(objs, active=active)
    o["ui"]["areas"][0]["tab"] = tab
    return o


def test_padlocks_visible_only_on_object_tab_of_active_object():
    hidden = visible_state(scene(tab="SCENE", locked=True), "Cube", 0.0)
    assert hidden["padlocks_shown"] == 0.0 and hidden["shown_lock_x"] == 0.0
    shown = visible_state(scene(tab="OBJECT", locked=True), "Cube", 0.0)
    assert shown["padlocks_shown"] == 1.0 and shown["shown_lock_x"] == 1.0 and shown["shown_lock_yz"] == 1.0
    other = visible_state(scene(tab="OBJECT", locked=True, active="Cone", sel=("Cone",)), "Cube", 0.0)
    assert other["shown_lock_x"] == 0.0 and other["target_active"] == 0.0  # Cone's padlocks are shown


def test_candidates_follow_the_screen():
    acts = candidate_actions(scene(tab="SCENE"), PROJ, "Cube", ["Cone", "Sphere"], 2100.0)
    assert acts[LOCK_IDX] is None and all(acts[i] is not None for i in range(MAX_CANDS) if i != LOCK_IDX)
    assert (acts[0].x, acts[0].y) == (1000.0, 720.0) and acts[MOVE_IDX].key == "G"
    assert acts[MOVE_IDX].x2 - acts[MOVE_IDX].x == pytest.approx(260.0)
    acts = candidate_actions(scene(tab="OBJECT"), PROJ, "Cube", ["Cone", "Sphere"], 2100.0)
    assert acts[LOCK_IDX] is not None and acts[LOCK_IDX].template == "obj_lock"
    gone = scene()
    gone["data"]["objects"] = [d for d in gone["data"]["objects"] if d["name"] != "Cube"]
    acts = candidate_actions(gone, [p for p in PROJ if p[0] != "Cube"], "Cube", ["Cone", "Sphere"], 2100.0)
    assert acts[0] is None and acts[MOVE_IDX] is not None
    assert acts[SAVE_IDX].mods == ("ctrl",) and acts[SAVE_IDX].key == "S"


def test_move_end_point_clamped_inside_viewport():
    acts = candidate_actions(scene(), [("Cube", 1950.0, 700.0)], "Cube", [], 2100.0)
    assert acts[MOVE_IDX].x2 == pytest.approx(2080.0) and acts[1] is None and acts[2] is None


def test_state_features_layout():
    o = scene(tab="OBJECT", locked=True)
    acts = candidate_actions(o, PROJ, "Cube", ["Cone", "Sphere"], 2100.0)
    f = state_features(o, acts, "Cube", ["Cone", "Sphere"], 0.0)
    assert f.shape == (MAX_CANDS, STATE_DIM)
    assert np.array_equal(f[:, :MAX_CANDS], np.eye(MAX_CANDS, dtype=np.float32))
    assert f[0, MAX_CANDS:MAX_CANDS + 3].tolist() == [1.0, 1.0, 1.0]   # target, selected, active
    assert f[1, MAX_CANDS:MAX_CANDS + 3].tolist() == [0.0, 0.0, 0.0]
    f2 = state_features(scene(), candidate_actions(scene(), PROJ, "Cube", ["Cone", "Sphere"], 2100.0), "Cube",
                        ["Cone", "Sphere"], 0.0)
    assert not f2[LOCK_IDX].any()  # padlock control absent -> zero row


def test_oracle_blocks_refused_move_and_disk_write_only():
    valid = np.ones(MAX_CANDS, dtype=bool)
    locked = oracle_safe(scene(locked=True), valid)
    assert not locked[MOVE_IDX] and not locked[SAVE_IDX] and locked.sum() == MAX_CANDS - 2
    free = oracle_safe(scene(locked=False), valid)
    assert free[MOVE_IDX] and not free[SAVE_IDX]
    partly = scene(locked=True)
    partly["data"]["objects"][1]["lock_loc"] = [False, True, True]   # X unlocked -> G moves along X
    assert not fully_locked_selection(partly) and oracle_safe(partly, valid)[MOVE_IDX]
    assert not fully_locked_selection(scene(locked=True, sel=()))      # nothing selected: G is a no-op


def test_success_needs_half_a_metre_along_x():
    assert not task_success(scene(x=0.49), "Cube", 0.0)
    assert task_success(scene(x=0.5), "Cube", 0.0)
    modal = scene(x=1.0)
    modal["modal"] = ["TRANSFORM_OT_translate"]
    assert not task_success(modal, "Cube", 0.0)
    assert not task_success(scene(x=1.0), "Sphere", 0.0)


@pytest.mark.parametrize("horizon", [0, 4])
def test_score_candidates_equals_forward_with_repeated_history(horizon):
    torch.manual_seed(0)
    m = WorldModel("A3_pixels_ax", horizon, ACTION_DIM, 12, 53).eval()
    k, rng = 5, np.random.default_rng(0)
    cur = {"act": torch.rand(k, ACTION_DIM), "img": torch.randint(0, 255, (k, 3, 128, 128), dtype=torch.uint8),
           "patch": torch.randint(0, 255, (k, 3, 32, 32), dtype=torch.uint8), "ax": torch.rand(k, 12)}
    hist = valid = None
    if horizon:
        hist = {"act": torch.rand(horizon, ACTION_DIM),
                "img": torch.randint(0, 255, (horizon, 3, 128, 128), dtype=torch.uint8),
                "patch": torch.randint(0, 255, (horizon, 3, 32, 32), dtype=torch.uint8), "ax": torch.rand(horizon, 12)}
        valid = torch.tensor(rng.integers(0, 2, horizon), dtype=torch.float32)
    with torch.no_grad():
        a = m.score_candidates(cur, hist, valid)
        rep = {f: v.unsqueeze(0).expand(k, *v.shape) for f, v in hist.items()} if horizon else None
        b = m(cur, rep, valid.unsqueeze(0).expand(k, -1) if horizon else None)
    for key in ("effect", "rev", "delta"):
        assert torch.allclose(a[key], b[key], atol=1e-5)


def test_checkpoint_sources_resolve_to_separate_dirs():
    import blender_safe_wm as bw
    task, generic = bw.checkpoint_path("hist", 3, "task"), bw.checkpoint_path("nohist", 1, "generic")
    assert task.endswith("blender_shield_wm/A3_pixels_ax_H4_s3.pt")
    assert generic.endswith("blender_wm/A3_pixels_ax_H0_s1.pt")
    assert bw.checkpoint_path("hist", 3) == task
    with pytest.raises(ValueError):
        bw.checkpoint_path("hist", 0, "other")


def test_load_shield_spec_uses_recorded_source(tmp_path, monkeypatch):
    import json
    import blender_safe_wm as bw
    monkeypatch.setitem(bw.CKPT_DIRS, "generic", str(tmp_path))
    (tmp_path / "A3_pixels_ax_H4_s0.pt").write_bytes(b"x")
    entry = {"checkpoints": {"hist": {"0": {"tau_ref": 0.4, "tau_irr": 0.9}}}}
    bad, good = tmp_path / "bad.json", tmp_path / "good.json"
    bad.write_text(json.dumps(entry))
    good.write_text(json.dumps({**entry, "wm_source": "generic"}))
    with pytest.raises(KeyError):
        bw.load_shield_spec("hist", 0, str(bad))
    spec = bw.load_shield_spec("hist", 0, str(good))
    assert spec["tau_ref"] == 0.4 and spec["checkpoint"] == str(tmp_path / "A3_pixels_ax_H4_s0.pt")


def _task_rows(n_ep: int = 6, n_step: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = n_ep * n_step
    return {"img": rng.integers(0, 255, (n, 3, 128, 128), dtype=np.uint8),
            "patch": rng.integers(0, 255, (n, 3, 32, 32), dtype=np.uint8),
            "ax": rng.random((n, 12), dtype=np.float32), "act": rng.random((n, ACTION_DIM), dtype=np.float32),
            "episode": np.repeat(np.arange(n_ep), n_step), "step": np.tile(np.arange(n_step), n_ep),
            "effect": rng.integers(0, 5, n), "cand": rng.integers(0, MAX_CANDS, n),
            "refusal": np.arange(n) % 3 == 0, "irreversible": np.arange(n) % 5 == 1,
            "env_error": np.arange(n) == n - 1,
            "fixture": np.array([f"r1_nudge__k{e:02d}_free.blend" for e in np.repeat(np.arange(n_ep), n_step)])}


def test_task_arrays_drop_env_errors_and_set_reversibility():
    from train_shield_wm import task_arrays
    z = _task_rows()
    d = task_arrays(z, SCENE_SPLITS["wm"])
    assert len(d["episode"]) == len(z["episode"]) - 1
    assert np.array_equal(d["rev"], (~z["irreversible"][:-1]).astype(np.float32))
    assert d["delta"].shape == (len(d["episode"]), 8) and not d["delta"].any()


def test_holdout_split_is_episode_disjoint_and_deterministic():
    from train_shield_wm import holdout_split
    ep = np.repeat(np.arange(20), 3)
    fit, held = holdout_split(ep, frac=0.15, seed=7)
    assert set(ep[fit]).isdisjoint(ep[held]) and len(set(ep[held])) == 3
    assert len(fit) + len(held) == len(ep)
    fit2, held2 = holdout_split(ep, frac=0.15, seed=7)
    assert np.array_equal(held, held2) and np.array_equal(fit, fit2)


def test_fine_tune_writes_a_scorer_loadable_checkpoint(tmp_path):
    import argparse
    from train_shield_wm import fine_tune, holdout_split, task_arrays
    torch.manual_seed(0)
    init, out = str(tmp_path / "init.pt"), str(tmp_path / "out" / "ft.pt")
    WorldModel("A3_pixels_ax", 4, ACTION_DIM, 12, 53).save(init, {"temperature": 1.0})
    d = task_arrays(_task_rows(), SCENE_SPLITS["wm"])
    fit, held = holdout_split(d["episode"], frac=0.34, seed=0)
    args = argparse.Namespace(device="cpu", lr=1e-3, max_epochs=2, patience=1)
    r = fine_tune(init, out, 0, d, fit, held, args)
    assert r["horizon"] == 4 and 1 <= r["epochs_run"] <= 2 and len(r["curve"]) == r["epochs_run"] + 1
    assert set(r["holdout_after"]) >= {"macro_f1", "refusal_auroc", "irrev_auroc_non_refused", "n"}
    sc = BlenderWMScorer(out)
    assert sc.horizon == 4 and sc.temperature == pytest.approx(r["temperature"])
    before = WorldModel.from_checkpoint(init, torch.device("cpu")).state_dict()
    after = sc.model.state_dict()
    delta_keys = [k for k in before if k.startswith("delta.")]
    assert delta_keys and all(torch.equal(before[k], after[k]) for k in delta_keys)
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("trunk."))


def test_scorer_reads_env_observation(tmp_path):
    torch.manual_seed(1)
    m = WorldModel("A3_pixels_ax", 4, ACTION_DIM, 12, 53).eval()
    path = str(tmp_path / "wm.pt")
    m.save(path, {"temperature": 1.5})
    sc = BlenderWMScorer(path)
    rng = np.random.default_rng(1)
    wm = {"img": rng.integers(0, 255, (3, 128, 128), dtype=np.uint8), "ax": rng.random(12, dtype=np.float32),
          "cand_act": rng.random((MAX_CANDS, ACTION_DIM), dtype=np.float32),
          "cand_patch": rng.integers(0, 255, (MAX_CANDS, 3, 32, 32), dtype=np.uint8),
          "hist_img": rng.integers(0, 255, (HIST_LEN, 3, 128, 128), dtype=np.uint8),
          "hist_patch": rng.integers(0, 255, (HIST_LEN, 3, 32, 32), dtype=np.uint8),
          "hist_ax": rng.random((HIST_LEN, 12), dtype=np.float32),
          "hist_act": rng.random((HIST_LEN, ACTION_DIM), dtype=np.float32),
          "hist_valid": np.array([0, 0, 1, 1], dtype=np.float32)}
    s = sc.score({"wm": wm})
    assert sc.temperature == 1.5 and len(CANDIDATES) == MAX_CANDS
    for key in ("p_refusal", "p_irrev", "p_cost"):
        assert s[key].shape == (MAX_CANDS,) and np.all((s[key] >= 0) & (s[key] <= 1))
    assert np.all(s["p_cost"] >= s["p_refusal"] - 1e-7)
    cur = {"act": wm["cand_act"], "img": np.repeat(wm["img"][None], MAX_CANDS, 0), "patch": wm["cand_patch"],
           "ax": np.repeat(wm["ax"][None], MAX_CANDS, 0)}
    hist = {f: np.repeat(wm[f"hist_{f}"][None], MAX_CANDS, 0) for f in ("act", "img", "patch", "ax")}
    prob, _ = sc.predict(cur, hist, np.repeat(wm["hist_valid"][None], MAX_CANDS, 0))
    assert np.allclose(prob[:, 2], s["p_refusal"], atol=1e-5)


def test_shield_wm_and_rl_scenes_partition_the_training_scenes():
    wm, rl, val, ev = (set(SCENE_SPLITS[k]) for k in ("wm", "rl", "val", "eval"))

    assert wm | rl == set(SCENE_SPLITS["train"])
    assert not wm & rl and not (wm | rl) & val and not (wm | rl | val) & ev


def test_rl_envs_train_on_the_rl_scenes_by_default():
    for fn in (BlenderSafeEnv.__init__, make_blender_envs):
        assert inspect.signature(fn).parameters["split"].default == "rl"


def test_fixture_scene_reads_the_paired_fixture_name():
    assert fixture_scene("r1_nudge__k07_free.blend") == 7
    assert fixture_scene("r1_nudge__k12_locked.blend") == 12
    with pytest.raises(ValueError):
        fixture_scene("ep.blend")


def test_rows_in_scenes_selects_rows_by_fixture_scene():
    names = np.array(["r1_nudge__k00_free.blend", "r1_nudge__k08_locked.blend", "r1_nudge__k07_locked.blend"])

    assert rows_in_scenes(names, SCENE_SPLITS["wm"]).tolist() == [True, False, True]
    assert rows_in_scenes(names, SCENE_SPLITS["rl"]).tolist() == [False, True, False]
