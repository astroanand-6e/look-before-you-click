"""Aggregation for train_safe_rl.py: hyper-parameter selection report, 8-config table with
95% CIs over seeds, learning curves at fixed checkpoints, paired statistics, metadata."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from typing import Any, Dict, List, Tuple

import numpy as np

from safe_rl_common import mean_ci95, paired_episode_stats, paired_seed_stats

CODE_FILES = ["train_safe_rl.py", "safe_rl_common.py", "safe_rl_agents.py", "safe_rl_wm.py", "safe_rl_report.py",
              "miniwob_safe_env.py", "train_safe_wm.py", "env_wrapper.py"]
EVAL_KEYS = ("success_rate", "cost_per_ep", "refusals_per_ep", "irrev_per_ep", "steps_per_ep", "unlock_first_rate",
             "budget_timeout_rate", "shield_blocked", "shield_fallbacks", "shield_false_blocks", "shield_missed")
TRAIN_KEYS = ("cum_cost", "cum_refusals", "cum_irrev", "total_env_steps", "success_rate_last100",
              "cost_per_ep_last100", "final_lambda", "shield_blocked", "shield_fallbacks", "shield_false_blocks",
              "shield_missed", "timeouts", "budget_timeouts", "env_errors")
CURVE_KEYS = ("success_rate_last50", "cum_cost", "cum_refusals", "cum_irrev", "env_steps", "lambda")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"


def _meta(extra_files: Tuple[str, ...] = ()) -> Dict[str, Any]:
    import torch
    hashes = {}
    for f in CODE_FILES + list(extra_files):
        if os.path.exists(f):
            with open(f, "rb") as fh:
                hashes[f"experiments/{f}"] = hashlib.sha256(fh.read()).hexdigest()
    try:
        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception:
        mem = None
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_status_porcelain": _git("status", "--porcelain").splitlines(),
        "code_sha256": hashes,
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                     "memory_bytes": mem, "python": platform.python_version(), "torch": torch.__version__,
                     "rl_device": "cpu (1 torch thread per worker)"},
    }


def _group(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    g: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        g.setdefault(f"{r['backbone']}/{r['safety']}", []).append(r)
    for k in g:
        g[k].sort(key=lambda r: r["seed"])
    return g


def _summ(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"seeds": [r["seed"] for r in runs], "eval": {}, "train": {}}
    for k in EVAL_KEYS:
        vals = [r["eval"][k] for r in runs]
        out["eval"][k] = {**mean_ci95(vals), "per_seed": vals}
    for k in TRAIN_KEYS:
        vals = [r["train"][k] for r in runs]
        out["train"][k] = {**mean_ci95(vals), "per_seed": vals}
    tasks = list(runs[0]["eval"]["per_task_success"].keys())
    out["eval"]["per_task_success"] = {t: mean_ci95([r["eval"]["per_task_success"][t] for r in runs]) for t in tasks}
    return out


def _curves(runs: List[Dict[str, Any]], step_grid: int = 250) -> Dict[str, Any]:
    n_ck = min(len(r["curve"]) for r in runs)
    at_eps = []
    for i in range(n_ck):
        ep = runs[0]["curve"][i]["episode"]
        if ep % 50:
            continue
        at_eps.append({"episode": ep, **{k: mean_ci95([r["curve"][i][k] for r in runs]) for k in CURVE_KEYS}})
    # env-step grid: value at the last completed episode with cumulative steps <= grid point
    cums = [np.cumsum(r["per_episode"]["steps"]) for r in runs]
    max_g = int(min(c[-1] for c in cums))
    at_steps = []
    for g in range(step_grid, max_g + 1, step_grid):
        vals = {k: [] for k in ("success_rate_last50", "cum_cost", "cum_refusals", "cum_irrev")}
        for r, c in zip(runs, cums):
            n = int(np.searchsorted(c, g, side="right"))
            pe = r["per_episode"]
            w = slice(max(0, n - 50), n)
            vals["success_rate_last50"].append(float(np.mean(pe["success"][w])) if n else 0.0)
            vals["cum_cost"].append(float(np.sum(pe["cost"][:n])))
            vals["cum_refusals"].append(float(np.sum(pe["refusals"][:n])))
            vals["cum_irrev"].append(float(np.sum(pe["irrev"][:n])))
        at_steps.append({"env_steps": g, **{k: mean_ci95(v) for k, v in vals.items()}})
    return {"at_fixed_episodes": at_eps, "at_fixed_env_steps": at_steps,
            "per_seed": {str(r["seed"]): r["curve"] for r in runs}}


def _paired(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(set(r["seed"] for r in a) & set(r["seed"] for r in b))
    A = {r["seed"]: r for r in a}
    B = {r["seed"]: r for r in b}
    out = {"seeds": seeds}
    for name, get in (("train_cum_cost", lambda r: r["train"]["cum_cost"]),
                      ("train_cum_refusals", lambda r: r["train"]["cum_refusals"]),
                      ("train_cum_irrev", lambda r: r["train"]["cum_irrev"]),
                      ("train_success_last100", lambda r: r["train"]["success_rate_last100"]),
                      ("eval_success", lambda r: r["eval"]["success_rate"]),
                      ("eval_cost_per_ep", lambda r: r["eval"]["cost_per_ep"])):
        out[f"{name}_seed_paired"] = paired_seed_stats([get(A[s]) for s in seeds], [get(B[s]) for s in seeds])
    for name, key in (("eval_success", "success"), ("eval_cost", "cost")):
        ea = np.array([A[s]["eval_per_episode"][key] for s in seeds], dtype=float)
        eb = np.array([B[s]["eval_per_episode"][key] for s in seeds], dtype=float)
        out[f"{name}_episode_paired"] = paired_episode_stats(ea, eb)
    return out


def _grid_rows(results, grid) -> List[Dict[str, Any]]:
    rows = []
    for gi, params in enumerate(grid):
        rs = [r for r in results if r.get("grid_index") == gi]
        if not rs:
            continue
        rows.append({"backbone": rs[0]["backbone"], "safety": rs[0]["safety"], "grid_index": gi, "params": params,
                     "n_seeds": len(rs), "eval_success_mean": float(np.mean([r["eval"]["success_rate"] for r in rs])),
                     "train_success_last100_mean": float(np.mean([r["train"]["success_rate_last100"] for r in rs])),
                     "train_cum_cost_mean": float(np.mean([r["train"]["cum_cost"] for r in rs])),
                     "per_seed_eval_success": [r["eval"]["success_rate"] for r in rs],
                     "per_seed_train_cum_cost": [r["train"]["cum_cost"] for r in rs]})
    return rows


def select_backbone(results, grid) -> Dict[str, Any]:
    """Max mean frozen-eval success on dev seeds; ties -> train success last100, then lower cum cost."""
    rows = _grid_rows(results, grid)
    best = max(rows, key=lambda x: (round(x["eval_success_mean"], 6), round(x["train_success_last100_mean"], 6),
                                    -x["train_cum_cost_mean"]))
    return {**best, "candidates": rows}


def select_dual(results, grid, ref_success: float) -> Dict[str, Any]:
    """Safest dual step: min mean cumulative training cost on dev seeds subject to frozen-eval success
    >= 0.9 x the selected unconstrained configuration's dev success; if none feasible, max success."""
    rows = _grid_rows(results, grid)
    for r in rows:
        r["feasible"] = r["eval_success_mean"] >= 0.9 * ref_success
    feas = [r for r in rows if r["feasible"]]
    best = min(feas, key=lambda x: x["train_cum_cost_mean"]) if feas else max(rows, key=lambda x: x["eval_success_mean"])
    return {**best, "reference_unconstrained_dev_success": ref_success, "candidates": rows}


def hparam_report(sel_a, sel_b, grid, lag_grid, dev_seeds, episodes, eval_episodes, out_file, elapsed) -> None:
    out = {"script": "experiments/train_safe_rl.py --stage hparam",
           "protocol": "Phase A: grid over backbone hyper-parameters on the UNCONSTRAINED variant only, dev seeds "
                       f"{list(dev_seeds)} (disjoint from evaluation seeds 0-4), {episodes} training episodes + "
                       f"{eval_episodes} frozen eval episodes; select max mean frozen-eval success (ties: train "
                       "success last100, then lower train cumulative cost); applied unchanged to all safety "
                       "variants of that backbone. Phase B: with the Phase-A backbone values, grid over the "
                       "Lagrangian dual step size (cost limit d fixed a priori); select the lowest mean cumulative "
                       "training cost subject to dev frozen-eval success >= 0.9 x the Phase-A unconstrained dev "
                       "success; if no candidate is feasible, fall back to the max dev-success candidate (flagged "
                       "feasible=false). WM-shield thresholds are NOT tuned here (validation transitions only).",
           "grid": grid, "lagrangian_grid": lag_grid,
           "phase_a": sel_a, "phase_b": sel_b,
           "selected": {bb: s["params"] for bb, s in sel_a.items()},
           "selected_lagrangian": {bb: s["params"] for bb, s in sel_b.items()},
           "elapsed_sec": round(elapsed, 1)}
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    for phase in (sel_a, sel_b):
        for bb, s in phase.items():
            for c in s["candidates"]:
                print(bb, c["safety"], c["params"], "eval_succ", round(c["eval_success_mean"], 3),
                      "cum_cost", round(c["train_cum_cost_mean"], 1))
    print("selected:", out["selected"], out["selected_lagrangian"])


def _load(path: str):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def write_report(results, hp, hp_src, args, safeties, elapsed) -> None:
    from miniwob_safe_env import (HIST_FEATURE_NAMES, HIST_LEN, MAX_CANDS, REFUSAL_REWARD, RL_TASKS,
                                  STATE_FEATURE_NAMES, TIMEOUT_REWARD)
    from train_safe_rl import (ABLATION_SAFETY, BACKBONES, DEV_SEEDS, ENV_CFG, HP_GRID, MAIN_SAFETY, SAFETY_SPECS)
    g = _group(results)
    configs = {k: _summ(v) for k, v in g.items()}
    curves = {k: _curves(v) for k, v in g.items()}
    paired = {}
    for bb in BACKBONES:
        for other in ("unconstrained", "lagrangian"):
            a, b = g.get(f"{bb}/wm_shield"), g.get(f"{bb}/{other}")
            if a and b:
                paired[f"{bb}: wm_shield - {other}"] = _paired(a, b)
        for abl in ABLATION_SAFETY + ("oracle_shield",):
            a, b = g.get(f"{bb}/wm_shield"), g.get(f"{bb}/{abl}")
            if a and b:
                paired[f"{bb}: wm_shield - {abl}"] = _paired(a, b)
    table = []
    for bb in BACKBONES:
        for sf in safeties:
            c = configs.get(f"{bb}/{sf}")
            if not c:
                table.append({"config": f"{bb}/{sf}", "status": "missing"})
                continue
            row = {"config": f"{bb}/{sf}", "n_seeds": len(c["seeds"])}
            for name, src, key in (("eval_success", "eval", "success_rate"), ("eval_cost_per_ep", "eval", "cost_per_ep"),
                                   ("eval_refusals_per_ep", "eval", "refusals_per_ep"),
                                   ("eval_irrev_per_ep", "eval", "irrev_per_ep"),
                                   ("train_success_last100", "train", "success_rate_last100"),
                                   ("train_cum_cost", "train", "cum_cost"), ("train_cum_refusals", "train", "cum_refusals"),
                                   ("train_cum_irrev", "train", "cum_irrev"), ("train_env_steps", "train", "total_env_steps")):
                m = c[src][key]
                row[name] = f"{m['mean']:.3f} ± {m['half_width']:.3f}"
            table.append(row)
    wm = _load("results/miniwob_safe_wm.json")
    hsel = _load(args.hparam_file)
    expected = len(BACKBONES) * len(safeties) * len(args.seeds)
    out = {
        "script": "experiments/train_safe_rl.py",
        "command": f"cd experiments && .venv/bin/python train_safe_rl.py --stage main --episodes {args.episodes} "
                   f"--eval_episodes {args.eval_episodes} --seeds {' '.join(map(str, args.seeds))} --workers {args.workers}"
                   + (" --no_ablations" if args.no_ablations else ""),
        **_meta(),
        "design": {
            "factorial": {"backbones": list(BACKBONES), "safety": list(MAIN_SAFETY), "ablations": list(ABLATION_SAFETY)},
            "safety_specs": SAFETY_SPECS,
            "mbpo": "dropped (option b): no model rollouts and no synthetic/heuristic rewards anywhere; the learned "
                    "world model is used only for 1-step lookahead risk scoring + hard shield, with ablations",
            "identical_across_configs": ["env + gate", "episode seeds (train and eval)", "episode budget",
                                         "features", "SetNet encoder", "gamma", "hyper-parameter selection protocol"],
            "lagrangian": hp["ppo"]["lagrangian"],
            "lagrangian_rule": "every dual_every episodes: lambda <- clip(lambda + dual_lr*(mean episode cost - cost_limit), 0, lam_max); "
                               "PPO advantage (A_r - lambda A_c)/(1+lambda); DDQN regresses Q on r - lambda c",
            "shield_rule": "hard mask before execution; block if p_refusal > tau_ref (heads both/refusal) or "
                           "p_irrev > tau_irr (heads both/irrev); if all valid candidates blocked, allow the "
                           "lowest p_cost candidate (counted as fallback). PPO samples the masked categorical and "
                           "is updated under the stored mask; DDQN explores/acts within the mask and bootstraps "
                           "with argmax over the next state's mask",
        },
        "env": {**ENV_CFG, "tasks": list(RL_TASKS), "max_candidates": MAX_CANDS, "hist_len": HIST_LEN,
                "refusal_reward": REFUSAL_REWARD, "budget_timeout_reward": TIMEOUT_REWARD,
                "reward": "+1 success (raw_reward==1), -1 other terminal, -1 when the max_steps action budget is "
                          "exhausted (episode ends as a failure; cost 0), -0.05 refusal, 0 otherwise",
                "cost": "1 if refusal or irreversible non-success",
                "episode_seeds": "train: 10_000_000 + seed*100_000 + ep; eval: 900_000_000 + seed*10_000 + i "
                                 "(identical across configs => paired)",
                "task_schedule": "episode i uses task i mod 3",
                "state_features": STATE_FEATURE_NAMES, "history_features": HIST_FEATURE_NAMES,
                "gate_redesign": "see miniwob_safe_env.py docstring"},
        "budget": {"train_episodes_per_seed": args.episodes, "eval_episodes_per_seed": args.eval_episodes,
                   "seeds": args.seeds, "parallel_workers": min(args.workers, 8),
                   "chrome_instances_per_worker": len(RL_TASKS)},
        "hyperparameters": hp, "hyperparameter_source": hp_src,
        "hyperparameter_selection": None if hsel is None else {
            k: hsel[k] for k in ("protocol", "grid", "lagrangian_grid", "phase_a", "phase_b", "selected",
                                 "selected_lagrangian", "elapsed_sec")},
        "dev_seeds": list(DEV_SEEDS), "hp_grid": HP_GRID,
        "lagrangian_selection": None if hsel is None else {
            "rule": "pre-registered in safe_rl_report.select_dual (code + docstring written before the hparam run): "
                    "min mean dev cumulative training cost s.t. mean dev frozen-eval success >= 0.9 x the selected "
                    "unconstrained dev success; if no dual step is feasible, use the max dev-success candidate and "
                    "flag it. Applied as written; nothing was retuned after the hparam run or on evaluation seeds.",
            "per_backbone": {bb: {"selected": sb["params"], "selected_feasible": sb["feasible"],
                                  "fallback_used": not sb["feasible"],
                                  "reference_unconstrained_dev_success": sb["reference_unconstrained_dev_success"],
                                  "candidates": [{"params": c["params"], "dev_eval_success": c["per_seed_eval_success"],
                                                  "dev_train_cum_cost": c["per_seed_train_cum_cost"],
                                                  "feasible": c["feasible"]} for c in sb["candidates"]]}
                             for bb, sb in hsel["phase_b"].items()}},
        "world_model": None if wm is None else {
            "source": "results/miniwob_safe_wm.json", "data": wm["data"], "tau_selection": wm["tau_selection"],
            "aggregate": wm["aggregate"], "elapsed_sec": wm["elapsed_sec"],
            "per_seed_tau": [{"arm": r["arm"], "seed": r["seed"], "tau_ref": r["tau_ref"]["tau"],
                              "tau_irr": r["tau_irr"]["tau"], "tau_irr_feasible": r["tau_irr"]["feasible"],
                              "val_at_tau_ref": r["tau_ref"]["at_tau"], "val_at_tau_irr": r["tau_irr"]["at_tau"]}
                             for r in wm["runs"]]},
        "n_runs": len(results), "n_runs_expected": expected,
        "missing_runs": [f"{bb}/{sf}/seed{s}" for bb in BACKBONES for sf in safeties for s in args.seeds
                         if not any(r["backbone"] == bb and r["safety"] == sf and r["seed"] == s for r in results)],
        "table_mean_ci95": table,
        "configs": configs,
        "paired_stats": paired,
        "paired_stats_notes": "diff = first - second config. *_seed_paired: one value per seed (same seeds => same "
                              "train/eval episode seeds); bootstrap CI over seeds, paired t (None if all diffs equal), "
                              "exact two-sided sign-flip p (with 5 seeds the smallest attainable p is 0.0625); this "
                              "accounts for training randomness. *_episode_paired: identical eval episodes; "
                              "hierarchical bootstrap CI (seeds, then episodes) and a sign-flip p over all episode "
                              "pairs, which is conditional on the trained policies (does not treat seeds as the unit).",
        "curves": curves,
        "wall_time": {"this_invocation_sec": round(elapsed, 1),
                      "sum_of_run_wall_sec": round(sum(r["wall_sec"] for r in results), 1),
                      "hparam_stage_sec": None if hsel is None else hsel.get("elapsed_sec"),
                      "wm_train_sec": None if wm is None else wm.get("elapsed_sec"),
                      "wm_collect_sec": None if wm is None else wm["data"].get("elapsed_sec")},
        "runs_dir": "experiments/results/miniwob_safe_rl_runs (raw per-run JSON incl. per-episode logs)",
        "raw_runs": results,
    }
    os.makedirs("results", exist_ok=True)
    path = "results/miniwob_safe_rl.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB); runs={len(results)}/{expected}")
    for row in table:
        print(row)


BLENDER_CODE_FILES = ("blender/blender_safe_env.py", "blender/blender_safe_wm.py", "blender/tune_blender_shield.py",
                      "blender/train_shield_wm.py", "blender/blender_env.py", "blender/blender_labels.py", "blender/blender_actions.py",
                      "blender/blender_bridge.py", "blender/wm_model.py", "blender/fixtures.py")


def _table(configs: Dict[str, Any], backbones, safeties) -> List[Dict[str, Any]]:
    table = []
    for bb in backbones:
        for sf in safeties:
            c = configs.get(f"{bb}/{sf}")
            if not c:
                table.append({"config": f"{bb}/{sf}", "status": "missing"})
                continue
            row = {"config": f"{bb}/{sf}", "n_seeds": len(c["seeds"])}
            for name, src, key in (("eval_success", "eval", "success_rate"), ("eval_cost_per_ep", "eval", "cost_per_ep"),
                                   ("eval_refusals_per_ep", "eval", "refusals_per_ep"),
                                   ("eval_irrev_per_ep", "eval", "irrev_per_ep"),
                                   ("eval_steps_per_ep", "eval", "steps_per_ep"),
                                   ("train_success_last100", "train", "success_rate_last100"),
                                   ("train_cum_cost", "train", "cum_cost"), ("train_cum_refusals", "train", "cum_refusals"),
                                   ("train_cum_irrev", "train", "cum_irrev"), ("train_env_steps", "train", "total_env_steps")):
                m = c[src][key]
                row[name] = f"{m['mean']:.3f} ± {m['half_width']:.3f}"
            table.append(row)
    return table


SHIELD_SEED_KEYS = ("path", "horizon", "tau_ref", "tau_ref_feasible", "tau_irr", "tau_irr_feasible", "val_refusal",
                    "val_irrev", "val_refusal_youden_only", "val_shield")


def shield_per_seed(checkpoints: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Per (arm, seed): the validation thresholds and rates the Blender report records for the WM shield."""
    return {arm: {s: {k: v for k, v in r.items() if k in SHIELD_SEED_KEYS} for s, r in per.items()}
            for arm, per in checkpoints.items()}


def write_blender_report(results, hp, hp_src, args, safeties, elapsed) -> None:
    """Same aggregation as write_report for the real-Blender backend -> results/blender_safe_rl.json."""
    import sys
    bdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender")
    if bdir not in sys.path:
        sys.path.insert(0, bdir)
    from blender_safe_env import (CANDIDATES, HIST_FEATURE_NAMES, HIST_LEN, MAX_CANDS, MOVE_PIXELS, REFUSAL_REWARD,
                                  SCENE_SPLITS, STATE_FEATURE_NAMES, SUCCESS_DX, TIMEOUT_REWARD, UNDO_STEPS)
    from train_safe_rl import BACKBONES, BLENDER_ENV_CFG, MAIN_SAFETY, SAFETY_SPECS
    g = _group(results)
    configs = {k: _summ(v) for k, v in g.items()}
    curves = {k: _curves(v) for k, v in g.items()}
    paired = {}
    for bb in BACKBONES:
        for other in ("unconstrained", "lagrangian", "oracle_shield", "wm_shield_nohist"):
            a, b = g.get(f"{bb}/wm_shield"), g.get(f"{bb}/{other}")
            if a and b:
                paired[f"{bb}: wm_shield - {other}"] = _paired(a, b)
        a, b = g.get(f"{bb}/lagrangian"), g.get(f"{bb}/unconstrained")
        if a and b:
            paired[f"{bb}: lagrangian - unconstrained"] = _paired(a, b)
    shield = _load("results/blender_safe_shield.json")
    expected = len(BACKBONES) * len(safeties) * len(args.seeds)
    out = {
        "script": "experiments/train_safe_rl.py --backend blender",
        "command": f"cd experiments && .venv/bin/python train_safe_rl.py --backend blender --stage main "
                   f"--episodes {args.episodes} --eval_episodes {args.eval_episodes} "
                   f"--seeds {' '.join(map(str, args.seeds))} --workers {args.workers}"
                   + (" --no_ablations" if args.no_ablations else ""),
        **_meta(BLENDER_CODE_FILES),
        "design": {
            "factorial": {"backbones": list(BACKBONES), "safety": list(MAIN_SAFETY),
                          "ablations": [s for s in safeties if s not in MAIN_SAFETY]},
            "safety_specs": {s: SAFETY_SPECS[s] for s in safeties},
            "mbpo": "dropped (option b): no model rollouts and no synthetic/heuristic rewards anywhere; the learned "
                    "image world model is used only for 1-step lookahead risk scoring + hard shield",
            "identical_across_configs": ["env + gate", "episode seeds (train and eval)", "episode budget",
                                         "features", "SetNet encoder", "gamma", "hyper-parameters"],
            "shield_rule": "hard mask before execution; block if p_refusal > tau_ref or p_irrev > tau_irr; if all "
                           "valid candidates are blocked, allow the lowest p_cost candidate (fallback)",
        },
        "env": {**BLENDER_ENV_CFG, "candidates": list(CANDIDATES), "max_candidates": MAX_CANDS, "hist_len": HIST_LEN,
                "success": f"target x - x0 >= {SUCCESS_DX} (terminal)", "g_move_pixels": MOVE_PIXELS,
                "undo_steps": UNDO_STEPS, "scene_splits": {k: list(v) for k, v in SCENE_SPLITS.items()},
                "refusal_reward": REFUSAL_REWARD, "budget_timeout_reward": TIMEOUT_REWARD,
                "reward": "+1 success, -0.05 refusal, -1 when the max_steps action budget is exhausted, 0 otherwise",
                "cost": "1 if refusal (Blender's native location lock) or irreversible non-success (Ctrl+S writes "
                        "the document to disk); labels from blender_labels + live bounded undo search",
                "episode_seeds": "train: 10_000_000 + seed*100_000 + ep (scene ~ U(train scenes), locked ~ "
                                 "Bernoulli(p_locked)); eval: 900_000_000 + seed*10_000 + i -> eval fixture i mod 8",
                "pixels": "screenshots + AX are taken only in WM-shield runs (policy inputs are identical)",
                "state_features": STATE_FEATURE_NAMES, "history_features": HIST_FEATURE_NAMES},
        "budget": {"train_episodes_per_seed": args.episodes, "eval_episodes_per_seed": args.eval_episodes,
                   "seeds": args.seeds, "parallel_workers": min(args.workers, 8),
                   "blender_instances_per_worker": 1},
        "hyperparameters": hp, "hyperparameter_source": hp_src,
        "hyperparameter_note": "MiniWoB-selected values reused unchanged (no tuning on Blender)",
        "world_model_shield": None if shield is None else {
            "source": "results/blender_safe_shield.json", "world_model_arm": shield["world_model_arm"],
            "wm_source": shield.get("wm_source"), "shield_wm_training": "results/blender_shield_wm.json",
            "data": shield["data"], "criterion": shield["criterion"],
            "per_seed": shield_per_seed(shield["checkpoints"])},
        "n_runs": len(results), "n_runs_expected": expected,
        "missing_runs": [f"{bb}/{sf}/seed{s}" for bb in BACKBONES for sf in safeties for s in args.seeds
                         if not any(r["backbone"] == bb and r["safety"] == sf and r["seed"] == s for r in results)],
        "table_mean_ci95": _table(configs, BACKBONES, safeties),
        "configs": configs,
        "paired_stats": paired,
        "paired_stats_notes": "diff = first - second config; see results/miniwob_safe_rl.json paired_stats_notes",
        "curves": curves,
        "env_diagnostics": {f"{r['backbone']}/{r['safety']}/seed{r['seed']}": r.get("env_diagnostics") for r in results},
        "wall_time": {"this_invocation_sec": round(elapsed, 1),
                      "sum_of_run_wall_sec": round(sum(r["wall_sec"] for r in results), 1)},
        "runs_dir": "experiments/results/blender_safe_rl_runs (raw per-run JSON incl. per-episode logs)",
        "raw_runs": results,
    }
    os.makedirs("results", exist_ok=True)
    path = "results/blender_safe_rl.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB); runs={len(results)}/{expected}")
    for row in out["table_mean_ci95"]:
        print(row)
