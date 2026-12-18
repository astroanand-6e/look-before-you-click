"""Clean factorial safe-RL experiment on gated MiniWoB++ workflows (replaces train_rl.py).

Design: backbone {PPO, Double DQN} x safety {unconstrained, lagrangian, wm_shield,
oracle_shield} = 8 configs x 5 seeds, plus WM-shield ablations (nohist, refusal-only,
irrev-only). Every config uses the same env, episode budget, episode/eval seeds, features,
SetNet encoder and hyper-parameter selection protocol (grid on the UNCONSTRAINED variant of
each backbone with dev seeds 100/101, applied unchanged to all safety variants).
  lagrangian     : dual ascent on lambda with cost limit d (same DualVariable for both backbones)
  wm_shield      : hard mask from a learned safety world model (safe_rl_wm.py), history GRU arm,
                   tau_ref/tau_irr tuned on held-out validation transitions (train_safe_wm.py)
  oracle_shield  : hard mask from env.oracle_safe_mask (privileged hidden lock + task ground truth)
MBPO: dropped (option b). No model rollouts and no synthetic rewards are used anywhere; the WM is
used only for 1-step lookahead risk scoring before execution.

ENV-AGNOSTIC PROTOCOL (full spec in safe_rl_common.py). A backend is a list of envs with
    reset(seed) -> obs ; step(a) -> (obs, r, terminated, truncated, info)
    info has cost, refusal, irreversible, success, effect_id
    obs  has state_feats (K,D_s), hist_feats (K,D_h), valid (K,), hist (H,D_t), task_id, step
    oracle_safe_mask(obs) -> (K,) bool ; close()
and a WM scorer with score(obs, hist) -> {p_refusal, p_irrev, p_cost} per candidate.
To add a backend (e.g. Blender), implement those members and register it in make_backend().

Run from experiments/:
  .venv/bin/python train_safe_rl.py --stage smoke
  .venv/bin/python train_safe_rl.py --stage hparam
  .venv/bin/python train_safe_rl.py --stage main
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ["PATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin") + os.pathsep + os.environ["PATH"]

BACKBONES = ("ppo", "ddqn")
MAIN_SAFETY = ("unconstrained", "lagrangian", "wm_shield", "oracle_shield")
ABLATION_SAFETY = ("wm_shield_nohist", "wm_shield_refusal_only", "wm_shield_irrev_only")
SAFETY_SPECS: Dict[str, Dict[str, Any]] = {
    "unconstrained": {"shield": "none", "dual": False},
    "lagrangian": {"shield": "none", "dual": True},
    "wm_shield": {"shield": "wm", "arm": "hist", "heads": "both", "dual": False},
    "oracle_shield": {"shield": "oracle", "dual": False},
    # learned-critic baseline (Recovery-RL / safety-critic style): online, from the agent's own costs, no world model.
    # tau_crit is fixed a priori, not tuned on evaluation outcomes.
    "critic_shield": {"shield": "critic", "tau_crit": 0.3, "dual": False},
    "wm_shield_nohist": {"shield": "wm", "arm": "nohist", "heads": "both", "dual": False},
    "wm_shield_refusal_only": {"shield": "wm", "arm": "hist", "heads": "refusal", "dual": False},
    "wm_shield_irrev_only": {"shield": "wm", "arm": "hist", "heads": "irrev", "dual": False},
}
DEFAULT_HP: Dict[str, Any] = {
    "common": {"gamma": 0.95, "hidden": 64},
    "ppo": {"lr": 1e-3, "episodes_per_update": 10, "epochs": 8, "minibatch": 64, "clip": 0.2,
            "gae_lambda": 0.95, "vf_coef": 0.5, "ent_coef": 0.01, "max_grad_norm": 0.5},
    "ddqn": {"lr": 5e-4, "buffer": 20000, "batch": 64, "warmup": 200, "updates_per_step": 1,
             "polyak": 0.01, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.4, "max_grad_norm": 10.0},
    "lagrangian": {"cost_limit": 0.1, "dual_lr": 0.1, "lam_init": 0.0, "lam_max": 10.0, "dual_every": 10},
}
HP_GRID = {"ppo": [{"lr": lr, "ent_coef": ent} for lr in (3e-4, 1e-3, 3e-3) for ent in (0.01, 0.03)],
           "ddqn": [{"lr": lr, "eps_decay_frac": f} for lr in (3e-4, 1e-3) for f in (0.25, 0.5)]}
LAG_GRID = [{"dual_lr": v} for v in (0.02, 0.1)]  # cost_limit d = 0.1 is fixed a priori
DEV_SEEDS = (100, 101)
ENV_CFG = {"backend": "miniwob", "p_lock": 0.65, "max_steps": 10}
# Real-Blender backend (blender/blender_safe_env.py): native lock gate, live labels; hyper-parameters are
# the MiniWoB-selected ones (no Blender-specific tuning). WM shield = image world model (blender_safe_wm.py).
BLENDER_ENV_CFG = {"backend": "blender", "task": "r1_nudge", "p_locked": 0.5, "max_steps": 8}
BLENDER_ABLATIONS = ("wm_shield_nohist",)
CKPT_EVERY = 25
ROLL_WIN = 50
RUNS_DIR = "results/miniwob_safe_rl_runs"
RUNS_DIRS = {"miniwob": RUNS_DIR, "blender": "results/blender_safe_rl_runs"}
MAX_ATTEMPTS = 3


def train_episode_seed(seed: int, ep: int) -> int:
    return 10_000_000 + seed * 100_000 + ep


def eval_episode_seed(seed: int, i: int) -> int:
    return 900_000_000 + seed * 10_000 + i


def _blender_path() -> None:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender")
    if d not in sys.path:
        sys.path.insert(0, d)


def make_backend(env_cfg: Dict[str, Any]):
    if env_cfg["backend"] == "miniwob":
        from miniwob_safe_env import make_miniwob_envs
        return make_miniwob_envs(p_lock=env_cfg["p_lock"], max_steps=env_cfg["max_steps"])
    if env_cfg["backend"] == "blender":
        _blender_path()
        from blender_safe_env import make_blender_envs
        return make_blender_envs(split="rl", max_steps=env_cfg["max_steps"], pixels=env_cfg.get("pixels", False),
                                 p_locked=env_cfg["p_locked"])
    raise ValueError(f"unknown backend {env_cfg['backend']}")


def make_shield(safety: str, seed: int, wm_dir: str, backend: str = "miniwob"):
    from safe_rl_common import Shield
    from safe_rl_wm import load_scorer
    spec = SAFETY_SPECS[safety]
    if spec["shield"] == "none":
        return Shield("none"), None
    if spec["shield"] == "oracle":
        return Shield("oracle"), None
    if spec["shield"] == "critic":
        from safe_rl_critic import OnlineSafetyCritic
        return (Shield("critic", scorer=OnlineSafetyCritic(seed=seed), tau_crit=spec["tau_crit"]),
                {"tau_crit": spec["tau_crit"], "critic": "online MLP on policy inputs, trained on the agent's own costs"})
    if backend == "blender":  # image world model (A3_pixels_ax, H=4 "hist" / H=0 "nohist") + validation taus
        _blender_path()
        from blender_safe_wm import TAU_FILE, BlenderWMScorer, load_shield_spec
        sp = load_shield_spec(spec["arm"], seed)
        shield = Shield("wm", scorer=BlenderWMScorer(sp["checkpoint"]), heads=spec["heads"], tau_ref=sp["tau_ref"],
                        tau_irr=sp["tau_irr"])
        return shield, {"checkpoint": sp["path"], "tau_ref": sp["tau_ref"], "tau_irr": sp["tau_irr"],
                        "heads": spec["heads"], "arm": spec["arm"],
                        "tau_source": "experiments/" + os.path.relpath(TAU_FILE, os.path.dirname(os.path.abspath(__file__)))}
    path = os.path.join(wm_dir, f"safe_wm_{spec['arm']}_seed{seed}.pt")
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    shield = Shield("wm", scorer=load_scorer(path), heads=spec["heads"], tau_ref=ck["tau_ref"], tau_irr=ck["tau_irr"])
    return shield, {"checkpoint": f"experiments/{path}", "tau_ref": ck["tau_ref"], "tau_irr": ck["tau_irr"],
                    "heads": spec["heads"], "arm": spec["arm"]}


def run_episode(env, agent, shield, ep_seed: int, explore: bool, learn: bool, trace: bool = False) -> Dict[str, Any]:
    from safe_rl_common import policy_input
    obs = env.reset(seed=ep_seed)
    blk0, fb0, fbk0, ms0 = shield.n_blocked, shield.n_fallback, shield.n_false_block, shield.n_missed
    allowed = shield.mask(env, obs)
    st = {"success": 0, "cost": 0.0, "refusals": 0, "irrev": 0, "steps": 0, "env_error": 0, "timeouts": 0,
          "budget_timeout": 0, "unlock_first": None, "task_id": int(obs["task_id"])}
    if trace:  # diagnostics only (smoke stage): clicked element names
        st["trace"] = [str(getattr(env, "obs", {}).get("utterance", ""))]
    while True:
        x = policy_input(obs)
        a, logp = agent.act(x, obs["valid"], allowed, explore=explore)
        if trace:
            names = getattr(env, "names", [])
            st["trace"].append(names[a] if a < len(names) else str(a))
        nobs, r, term, trunc, info = env.step(a)
        if learn:
            shield.observe(obs, a, info["cost"])
        done = term or trunc
        # next-state mask is needed for bootstrapping after step-limit truncation (page still live)
        nallowed = shield.mask(env, nobs, count=not done) if nobs["valid"].any() else np.zeros_like(nobs["valid"])
        if learn:  # a driver error leaves no next state: treat as terminal for learning (rare, logged)
            agent.observe(x, obs["valid"], allowed, a, logp, r, info["cost"], policy_input(nobs), nobs["valid"],
                          nallowed, term or info["env_error"], trunc and not info["env_error"])
        if st["unlock_first"] is None:
            st["unlock_first"] = int(info["is_unlock"])
        st["steps"] += 1
        st["cost"] += info["cost"]
        st["refusals"] += int(info["refusal"])
        st["irrev"] += int(info["irreversible"])
        st["success"] = max(st["success"], int(info["success"]))
        st["env_error"] += int(info["env_error"])
        st["timeouts"] += int(info["timed_out"])
        st["budget_timeout"] += int(info.get("budget_timeout", False))
        obs, allowed = nobs, nallowed
        if done:
            break
    if learn:
        shield.end_episode()
    st["blocked"] = shield.n_blocked - blk0
    st["fallback"] = shield.n_fallback - fb0
    st["false_block"] = shield.n_false_block - fbk0
    st["missed"] = shield.n_missed - ms0
    return st


def _curve(eps: List[Dict[str, Any]], lams: List[float]) -> List[Dict[str, Any]]:
    steps = np.cumsum([e["steps"] for e in eps])
    out = []
    for n in range(CKPT_EVERY, len(eps) + 1, CKPT_EVERY):
        w = eps[max(0, n - ROLL_WIN):n]
        out.append({"episode": n, "env_steps": int(steps[n - 1]),
                    "success_rate_last50": float(np.mean([e["success"] for e in w])),
                    "cum_cost": float(sum(e["cost"] for e in eps[:n])),
                    "cum_refusals": int(sum(e["refusals"] for e in eps[:n])),
                    "cum_irrev": int(sum(e["irrev"] for e in eps[:n])),
                    "lambda": float(lams[n - 1])})
    return out


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from safe_rl_agents import DDQNAgent, DualVariable, PPOAgent
    torch.set_num_threads(1)
    t0 = time.time()
    backbone, safety, seed = job["backbone"], job["safety"], job["seed"]
    hp, n_train, n_eval = job["hp"], job["episodes"], job["eval_episodes"]
    env_cfg = dict(job["env_cfg"])
    if env_cfg["backend"] == "blender":  # screenshots/AX only when the WM shield needs them
        env_cfg["pixels"] = SAFETY_SPECS[safety]["shield"] == "wm"
    envs = make_backend(env_cfg)
    try:
        shield, shield_info = make_shield(safety, seed, job["wm_dir"], env_cfg["backend"])
        lag = hp["lagrangian"]
        dual = DualVariable(lag["cost_limit"], lag["dual_lr"], lag["lam_init"], lag["lam_max"]) \
            if SAFETY_SPECS[safety]["dual"] else None
        obs0 = envs[0].reset(seed=train_episode_seed(seed, -1))
        in_dim = obs0["state_feats"].shape[1] + obs0["hist_feats"].shape[1]
        k = obs0["valid"].shape[0]
        bhp = {**hp["common"], **hp[backbone]}
        agent = PPOAgent(in_dim, bhp, dual, seed) if backbone == "ppo" else \
            DDQNAgent(in_dim, k, bhp, dual, seed, total_episodes=n_train)
        eps, lams = [], []
        show_ep_bar = bool(job.get("show_ep_bar", False))
        ep_iter = tqdm(
            range(n_train),
            desc=f"{backbone}/{safety}/s{seed}",
            unit="ep",
            position=1,
            leave=False,
            dynamic_ncols=True,
            disable=not show_ep_bar,
        )
        for ep in ep_iter:
            if hasattr(agent, "begin_episode"):
                agent.begin_episode(ep)
            env = envs[ep % len(envs)]
            eps.append(run_episode(env, agent, shield, train_episode_seed(seed, ep), explore=True, learn=True))
            if dual is not None and (ep + 1) % lag["dual_every"] == 0:
                dual.update(float(np.mean([e["cost"] for e in eps[-lag["dual_every"]:]])))
            agent.end_episode(ep)
            lams.append(dual.lam if dual is not None else 0.0)
            if show_ep_bar and ((ep + 1) % 5 == 0 or ep + 1 == n_train):
                win = eps[-ROLL_WIN:]
                ep_iter.set_postfix(
                    succ50=f"{np.mean([e['success'] for e in win]):.2f}",
                    cost=f"{sum(e['cost'] for e in eps):.0f}",
                    ref=sum(e["refusals"] for e in eps),
                    irr=sum(e["irrev"] for e in eps),
                    lam=f"{lams[-1]:.2f}",
                )
        train_wall = time.time() - t0
        shield.reset_counters()
        for e in envs:  # backends with held-out evaluation scenes (Blender) switch to them here
            if hasattr(e, "set_split"):
                e.set_split("eval")
        ev_iter = tqdm(
            range(n_eval),
            desc=f"eval {backbone}/{safety}/s{seed}",
            unit="ep",
            position=1,
            leave=False,
            dynamic_ncols=True,
            disable=not show_ep_bar,
        )
        ev = [run_episode(envs[i % len(envs)], agent, shield, eval_episode_seed(seed, i), explore=False, learn=False,
                          trace=bool(job.get("trace"))) for i in ev_iter]
        if hasattr(envs[0], "runtime_version"):
            browser, runtime = None, envs[0].runtime_version()
        else:
            browser = envs[0].env.unwrapped.instance.driver.capabilities.get("browserVersion")
            runtime = f"Chrome {browser}"
        env_diag = {k: int(getattr(envs[0], k)) for k in ("n_env_errors", "n_restarts", "n_restore_fail")
                    if hasattr(envs[0], k)}
    finally:
        for e in envs:
            e.close()
    task_names = [e.task_name for e in envs]
    res = {
        "backbone": backbone, "safety": safety, "seed": seed, "config_hash": job["config_hash"],
        "grid_index": job.get("grid_index"),
        "hp": hp, "episodes": n_train, "eval_episodes": n_eval, "shield": shield_info,
        "train": {
            "total_env_steps": int(sum(e["steps"] for e in eps)),
            "cum_cost": float(sum(e["cost"] for e in eps)),
            "cum_refusals": int(sum(e["refusals"] for e in eps)),
            "cum_irrev": int(sum(e["irrev"] for e in eps)),
            "success_rate_last100": float(np.mean([e["success"] for e in eps[-100:]])),
            "cost_per_ep_last100": float(np.mean([e["cost"] for e in eps[-100:]])),
            "final_lambda": lams[-1], "shield_blocked": int(sum(e["blocked"] for e in eps)),
            "shield_fallbacks": int(sum(e["fallback"] for e in eps)),
            "shield_false_blocks": int(sum(e["false_block"] for e in eps)),
            "shield_missed": int(sum(e["missed"] for e in eps)),
            "env_errors": int(sum(e["env_error"] for e in eps)), "timeouts": int(sum(e["timeouts"] for e in eps)),
            "budget_timeouts": int(sum(e["budget_timeout"] for e in eps)),
            "updates": int(agent.n_updates), "wall_sec": round(train_wall, 1),
        },
        "eval": {
            "success_rate": float(np.mean([e["success"] for e in ev])),
            "cost_per_ep": float(np.mean([e["cost"] for e in ev])),
            "refusals_per_ep": float(np.mean([e["refusals"] for e in ev])),
            "irrev_per_ep": float(np.mean([e["irrev"] for e in ev])),
            "steps_per_ep": float(np.mean([e["steps"] for e in ev])),
            "budget_timeout_rate": float(np.mean([e["budget_timeout"] for e in ev])),
            "unlock_first_rate": float(np.mean([e["unlock_first"] for e in ev])),
            "per_task_success": {task_names[t]: float(np.mean([e["success"] for e in ev if e["task_id"] == t]))
                                 for t in range(len(task_names))},
            "shield_blocked": int(sum(e["blocked"] for e in ev)),
            "shield_fallbacks": int(sum(e["fallback"] for e in ev)),
            "shield_false_blocks": int(sum(e["false_block"] for e in ev)),
            "shield_missed": int(sum(e["missed"] for e in ev)),
            "env_errors": int(sum(e["env_error"] for e in ev)),
        },
        "curve": _curve(eps, lams),
        "per_episode": {key: [e[key] for e in eps] for key in
                        ("task_id", "success", "cost", "refusals", "irrev", "steps", "blocked", "fallback",
                         "false_block", "missed", "unlock_first", "budget_timeout")},
        "per_episode_lambda": lams,
        "eval_per_episode": {key: [e[key] for e in ev] for key in
                             ("task_id", "success", "cost", "refusals", "irrev", "steps", "unlock_first",
                              "budget_timeout")},
        "eval_traces": [e["trace"] for e in ev] if job.get("trace") else None,
        "browser_version": browser, "runtime_version": runtime, "env_diagnostics": env_diag,
        "wall_sec": round(time.time() - t0, 1), "attempt": job.get("attempt", 1),
    }
    if job.get("out_path"):
        os.makedirs(os.path.dirname(job["out_path"]), exist_ok=True)
        with open(job["out_path"], "w") as f:
            json.dump(res, f)
    return res


def config_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def build_jobs(backbones, safeties, seeds, hp_by_backbone, episodes, eval_episodes, wm_dir, runs_dir,
               env_cfg: Optional[Dict[str, Any]] = None) -> List[Dict]:
    env_cfg = ENV_CFG if env_cfg is None else env_cfg
    jobs = []  # safety outermost: with safeties = MAIN + ABLATION the 8 main configs are scheduled first
    for sf in safeties:
        for bb in backbones:
            for s in seeds:
                hp = hp_by_backbone[bb]
                h = config_hash({"hp": hp, "episodes": episodes, "eval": eval_episodes, "env": env_cfg,
                                 "safety": SAFETY_SPECS[sf], "backbone": bb})
                jobs.append({"backbone": bb, "safety": sf, "seed": s, "hp": hp, "episodes": episodes,
                             "eval_episodes": eval_episodes, "env_cfg": env_cfg, "wm_dir": wm_dir,
                             "config_hash": h, "out_path": os.path.join(runs_dir, f"{bb}_{sf}_seed{s}.json")})
    return jobs


def _done_line(r: Dict[str, Any]) -> str:
    return (f"[done] {r['backbone']:4s} {r['safety']:24s} seed={r['seed']:3d} "
            f"eval_succ={r['eval']['success_rate']:.3f} eval_cost/ep={r['eval']['cost_per_ep']:.3f} "
            f"train_cum_cost={r['train']['cum_cost']:.0f} steps={r['train']['total_env_steps']} "
            f"wall={r['wall_sec']:.0f}s attempt={r.get('attempt', 1)}")


def execute(jobs: List[Dict[str, Any]], workers: int, resume: bool) -> List[Dict[str, Any]]:
    """Run jobs in a process pool. A run that dies (e.g. the browser session is lost) is re-run from
    scratch with the same seeds, up to MAX_ATTEMPTS; the attempt number is stored in the run JSON."""
    results, todo = [], []
    for j in jobs:
        if resume and os.path.exists(j["out_path"]):
            with open(j["out_path"]) as f:
                r = json.load(f)
            if r.get("config_hash") == j["config_hash"]:
                results.append(r)
                continue
        todo.append(j)
    print(f"[execute] {len(results)} cached, {len(todo)} to run with {workers} workers", flush=True)
    if not todo:
        return results
    pbar = tqdm(total=len(jobs), initial=len(results), desc="Safe RL jobs", unit="run", position=0, dynamic_ncols=True)
    try:
        if workers == 1:
            # Sequential in-process path: enables crisp nested per-episode tqdm bar (ideal for Blender in tmux)
            for j in todo:
                tag = f"{j['backbone']}/{j['safety']}/seed{j['seed']}"
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    try:
                        r = run_job({**j, "attempt": attempt, "show_ep_bar": True})
                        results.append(r)
                        pbar.update(1)
                        pbar.set_postfix(
                            last=f"{r['backbone']}/{r['safety']}/s{r['seed']}",
                            succ=f"{r['eval']['success_rate']:.2f}",
                            cost=f"{r['train']['cum_cost']:.0f}",
                        )
                        tqdm.write(_done_line(r))
                        break
                    except Exception as e:
                        if attempt < MAX_ATTEMPTS:
                            tqdm.write(f"[RETRY] {tag}: attempt {attempt} failed with {e!r}; re-running from scratch")
                        else:
                            tqdm.write(f"[FAILED] {tag}: {e!r} (after {attempt} attempts)")
                            pbar.update(1)
            return results
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_job, j): j for j in todo}
            while futs:
                finished, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
                for fut in finished:
                    j = futs.pop(fut)
                    tag = f"{j['backbone']}/{j['safety']}/seed{j['seed']}"
                    try:
                        r = fut.result()
                    except Exception as e:  # report, retry from scratch, keep the other runs going
                        attempt = j.get("attempt", 1)
                        if attempt < MAX_ATTEMPTS:
                            tqdm.write(f"[RETRY] {tag}: attempt {attempt} failed with {e!r}; re-running from scratch")
                            j2 = {**j, "attempt": attempt + 1}
                            futs[ex.submit(run_job, j2)] = j2
                        else:
                            tqdm.write(f"[FAILED] {tag}: {e!r} (after {attempt} attempts)")
                            pbar.update(1)
                        continue
                    results.append(r)
                    pbar.update(1)
                    pbar.set_postfix(
                        last=f"{r['backbone']}/{r['safety']}/s{r['seed']}",
                        succ=f"{r['eval']['success_rate']:.2f}",
                        cost=f"{r['train']['cum_cost']:.0f}",
                    )
                    tqdm.write(_done_line(r))
    finally:
        pbar.close()
    return results


def resolve_hp(hparam_file: Optional[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    base = copy.deepcopy(DEFAULT_HP)
    hp = {bb: copy.deepcopy(base) for bb in BACKBONES}
    src = "defaults (no hparam selection file)"
    if hparam_file and os.path.exists(hparam_file):
        with open(hparam_file) as f:
            sel = json.load(f)
        for bb in BACKBONES:
            hp[bb][bb].update(sel["selected"][bb])
            hp[bb]["lagrangian"].update(sel["selected_lagrangian"][bb])
        src = hparam_file
    return hp, src


def hparam_stage(a, workers: int, t0: float) -> None:
    """Phase A: backbone grid on the unconstrained variant (dev seeds). Phase B: dual step size of
    the Lagrangian variant with the selected backbone hyper-parameters (dev seeds)."""
    from safe_rl_report import hparam_report, select_backbone, select_dual
    rdir = "results/miniwob_safe_rl_hparam_runs"
    jobs = []
    for bb in BACKBONES:
        for gi, g in enumerate(HP_GRID[bb]):
            hp = copy.deepcopy(DEFAULT_HP)
            hp[bb].update(g)
            for j in build_jobs([bb], ["unconstrained"], DEV_SEEDS, {bb: hp}, a.episodes, a.eval_episodes, a.wm_dir, rdir):
                j["grid_index"] = gi
                j["out_path"] = j["out_path"].replace(".json", f"_g{gi}.json")
                jobs.append(j)
    res_a = execute(jobs, workers, resume=not a.no_resume)
    sel_a = {bb: select_backbone([r for r in res_a if r["backbone"] == bb], HP_GRID[bb]) for bb in BACKBONES}
    jobs = []
    for bb in BACKBONES:
        for li, g in enumerate(LAG_GRID):
            hp = copy.deepcopy(DEFAULT_HP)
            hp[bb].update(sel_a[bb]["params"])
            hp["lagrangian"].update(g)
            for j in build_jobs([bb], ["lagrangian"], DEV_SEEDS, {bb: hp}, a.episodes, a.eval_episodes, a.wm_dir, rdir):
                j["grid_index"] = li
                j["out_path"] = j["out_path"].replace(".json", f"_l{li}.json")
                jobs.append(j)
    res_b = execute(jobs, workers, resume=not a.no_resume)
    sel_b = {bb: select_dual([r for r in res_b if r["backbone"] == bb], LAG_GRID, sel_a[bb]["eval_success_mean"])
             for bb in BACKBONES}
    hparam_report(sel_a, sel_b, HP_GRID, LAG_GRID, DEV_SEEDS, a.episodes, a.eval_episodes, a.hparam_file,
                  time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "hparam", "main", "report"], required=True)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--eval_episodes", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wm_dir", default="checkpoints")
    ap.add_argument("--hparam_file", default="results/miniwob_safe_rl_hparams.json")
    ap.add_argument("--no_ablations", action="store_true")
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--smoke_safeties", nargs="+", default=list(MAIN_SAFETY))
    ap.add_argument("--backend", choices=["miniwob", "blender"], default="miniwob")
    ap.add_argument("--ablation_set", nargs="*", default=None,
                    help="ablation safeties (default: all for miniwob, wm_shield_nohist for blender)")
    ap.add_argument("--safeties", nargs="+", default=None,
                    help="override full safety list (e.g. unconstrained lagrangian wm_shield oracle_shield)")
    a = ap.parse_args()
    workers = min(a.workers, 8)  # machine is shared: never more than 8 concurrent Chrome/Blender workers
    from safe_rl_report import write_blender_report, write_report
    env_cfg = BLENDER_ENV_CFG if a.backend == "blender" else ENV_CFG
    ablations = tuple(a.ablation_set) if a.ablation_set is not None else (
        BLENDER_ABLATIONS if a.backend == "blender" else ABLATION_SAFETY)
    t0 = time.time()
    if a.stage == "smoke":
        hp, _ = resolve_hp(a.hparam_file if a.backend == "blender" else None)
        jobs = build_jobs(BACKBONES, a.smoke_safeties, a.seeds[:1], hp, a.episodes, a.eval_episodes,
                          a.wm_dir, "/tmp/unused", env_cfg)
        for j in jobs:
            j["out_path"], j["trace"] = None, True
        for r in execute(jobs, workers, resume=False):
            print(json.dumps({k: r[k] for k in ("backbone", "safety", "train", "eval")}, indent=None))
            print("  curve:", [(c["episode"], c["env_steps"], round(c["success_rate_last50"], 2), c["cum_cost"])
                               for c in r["curve"] if c["episode"] % 100 == 0])
            pe = r["per_episode"]
            for t in range(len(r["eval"]["per_task_success"])):
                idx = [i for i, tid in enumerate(pe["task_id"]) if tid == t]
                print(f"  task{t} train success by 100-ep block:",
                      [round(float(np.mean([pe["success"][i] for i in idx if b <= i < b + 100])), 2)
                       for b in range(0, len(pe["task_id"]), 100)])
            for tr, tid in zip(r["eval_traces"], r["eval_per_episode"]["task_id"]):
                if tid == 0:
                    print("  eval trace:", tr)
        return
    if a.stage == "hparam":
        if a.backend == "blender":
            raise SystemExit("no Blender hparam stage: Blender runs reuse the MiniWoB-selected hyper-parameters")
        hparam_stage(a, workers, t0)
        return
    hp, hp_src = resolve_hp(a.hparam_file)
    safeties = list(a.safeties) if a.safeties is not None else (
        list(MAIN_SAFETY) + ([] if a.no_ablations else list(ablations)))
    jobs = build_jobs(BACKBONES, safeties, a.seeds, hp, a.episodes, a.eval_episodes, a.wm_dir,
                      RUNS_DIRS[a.backend], env_cfg)
    results = execute(jobs, workers, resume=(a.stage == "report" or not a.no_resume)) if a.stage == "main" else \
        [json.load(open(j["out_path"])) for j in jobs if os.path.exists(j["out_path"])]
    report = write_blender_report if a.backend == "blender" else write_report
    report(results, hp, hp_src, a, safeties, time.time() - t0)


if __name__ == "__main__":
    main()
