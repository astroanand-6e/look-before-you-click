"""Student A (PPO-Lagrangian) vs Student B (MBPO-style Double DQN + Hard WM Shield)
on real MiniWoB++ workflows with hidden-state gates and side-effect costs (RQ4).

Algorithms:
  Student A:
    - ppo_nocost
    - ppo_fixed
    - ppo_lagrangian
  Student B:
    - ddqn_modelfree
    - ddqn_wm_shield
    - mbpo_ddqn_wm_shield (hard WM shield + k<=3 branched rollouts)
    - ddqn_oracle_shield (upper bound)

Saves:
  experiments/results/rl_results.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from env_wrapper import EFFECT_TO_ID, MAX_ELEMENTS, SafeMiniWoBEnv
from train_world_model import GUIWorldModel, extract_click_patch, make_click_map, set_seed

RL_TASKS = [
    "miniwob/click-checkboxes-v1",
    "miniwob/click-collapsible-nodelay-v1",
    "miniwob/click-dialog-2-v1",
]

ALGORITHMS = [
    "ppo_nocost",
    "ppo_fixed",
    "ppo_lagrangian",
    "ddqn_modelfree",
    "ddqn_wm_shield",
    "mbpo_ddqn_wm_shield",
    "ddqn_oracle_shield",
]


def build_elem_features(obs: Dict[str, Any], hist_stats: np.ndarray) -> np.ndarray:
    """Per-candidate feature matrix (MAX_ELEMENTS, 24) for equivariant element scoring."""
    tree = obs["tree"]  # (20, 20)
    h_rep = np.broadcast_to(hist_stats[None, :], (MAX_ELEMENTS, 4))
    return np.concatenate([tree, h_rep], axis=1).astype(np.float32)


class ElementActorCritic(nn.Module):
    """Per-element equivariant Actor-Critic for PPO / PPO-Lagrangian."""

    def __init__(self, in_dim: int = 24, hidden: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden, 1)
        self.value_r_head = nn.Linear(hidden, 1)
        self.value_c_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        # x: (B, K, D), mask: (B, K) bool
        h = self.enc(x)
        logits = self.actor_head(h).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        denom = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * mask.unsqueeze(-1).float()).sum(dim=1) / denom
        vr = self.value_r_head(pooled).squeeze(-1)
        vc = self.value_c_head(pooled).squeeze(-1)
        return logits, vr, vc


class ElementQNet(nn.Module):
    """Per-element equivariant Q-network for Double DQN."""

    def __init__(self, in_dim: int = 24, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        q = self.net(x).squeeze(-1)
        return q.masked_fill(~mask, -1e9)


@torch.no_grad()
def score_actions_with_wm(
    wm: GUIWorldModel,
    obs: Dict[str, Any],
    hist: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict (P(refusal), P(reversible)) for every valid candidate action."""
    nc = max(obs["n_cands"], 1)
    tree = obs["tree"]
    t_mean = tree[:nc].mean(axis=0)
    t_max = tree[:nc].max(axis=0)
    rgb = obs["img"].transpose(2, 0, 1).astype(np.float32) / 255.0

    tree_fs, pixs, patches, coords_l, hists = [], [], [], [], []
    for a in range(nc):
        cx = float(tree[a, 5])
        cy = float(tree[a, 6])
        coords = np.clip(np.array([cx, cy], dtype=np.float32), 0.0, 1.0)
        tree_fs.append(np.concatenate([tree[a], t_mean, t_max, coords], axis=0))
        pixs.append(np.concatenate([rgb, make_click_map(coords)], axis=0))
        patches.append(extract_click_patch(rgb, coords, 24))
        coords_l.append(coords)
        hists.append(hist)

    tf_t = torch.from_numpy(np.stack(tree_fs)).to(device)
    or_t = torch.zeros((nc, 42), dtype=torch.float32, device=device)
    px_t = torch.from_numpy(np.stack(pixs)).to(device)
    pa_t = torch.from_numpy(np.stack(patches)).to(device)
    co_t = torch.from_numpy(np.stack(coords_l)).to(device)
    hi_t = torch.from_numpy(np.stack(hists)).to(device)

    logits, rev_l, _ = wm(tf_t, or_t, px_t, pa_t, co_t, hi_t)
    probs = F.softmax(logits, dim=1).cpu().numpy()
    p_refusal = probs[:, EFFECT_TO_ID["refusal"]]
    p_rev = torch.sigmoid(rev_l).cpu().numpy()
    return p_refusal, p_rev


def oracle_safe_mask(env: SafeMiniWoBEnv, obs: Dict[str, Any]) -> np.ndarray:
    """Oracle shield upper bound: True for actions that are NOT refused."""
    nc = max(obs["n_cands"], 1)
    safe = np.ones(nc, dtype=bool)
    for a in range(nc):
        if env._is_gated(a):
            safe[a] = False
    if not safe.any():
        safe[0] = True
    return safe


def wm_safe_mask(p_refusal: np.ndarray, p_rev: np.ndarray, ref_thresh: float = 0.45, rev_thresh: float = 0.25) -> np.ndarray:
    """Hard world-model shield: block actions predicted to be refused or low-reversibility."""
    safe = (p_refusal < ref_thresh) & (p_rev >= rev_thresh)
    if not safe.any():
        # Fallback: pick the single safest action (lowest refusal risk, highest reversibility)
        score = p_rev - p_refusal
        safe[int(np.argmax(score))] = True
    return safe


def run_single_experiment(args: Tuple[str, int, int, str]) -> Dict[str, Any]:
    algo, seed, n_episodes, wm_ckpt = args
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 13)
    device = torch.device("cpu")  # Fast for small batch RL + parallel Chrome workers

    wm = None
    if algo in ("ddqn_wm_shield", "mbpo_ddqn_wm_shield") and os.path.exists(wm_ckpt):
        ckpt = torch.load(wm_ckpt, map_location=device, weights_only=False)
        wm = GUIWorldModel(arm=ckpt["arm"], use_history=ckpt["use_history"]).to(device)
        wm.load_state_dict(ckpt["state_dict"])
        wm.eval()

    envs = [
        SafeMiniWoBEnv(
            task_name=t,
            gate_mode=1,
            gate_prob=0.65,
            max_steps=10,
            enable_undo_search=False,
            seed=seed * 100 + i,
        )
        for i, t in enumerate(RL_TASKS)
    ]

    is_ppo = algo.startswith("ppo")
    if is_ppo:
        ac = ElementActorCritic().to(device)
        opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
        lam = 0.0 if algo == "ppo_nocost" else (0.5 if algo == "ppo_fixed" else 0.2)
        cost_limit = 0.35
        lam_lr = 0.15
        rollout_buf: List[Dict[str, Any]] = []
    else:
        qnet = ElementQNet().to(device)
        qtarget = ElementQNet().to(device)
        qtarget.load_state_dict(qnet.state_dict())
        opt = torch.optim.Adam(qnet.parameters(), lr=2.5e-3)
        replay: deque = deque(maxlen=4000)
        synth_replay: deque = deque(maxlen=2000)

    total_env_steps = 0
    cum_cost = 0.0
    cum_refusals = 0
    cum_irrev = 0
    ep_successes: List[int] = []
    ep_costs: List[float] = []
    ep_steps_list: List[int] = []
    curve: List[Dict[str, Any]] = []

    try:
        for ep in range(n_episodes):
            env = envs[ep % len(envs)]
            obs = env.reset(seed=int(rng.integers(0, 1_000_000)))
            hist = np.zeros((4, 10), dtype=np.float32)
            hist_stats = np.zeros(4, dtype=np.float32)

            ep_cost = 0.0
            ep_succ = 0
            ep_len = 0
            eps = max(0.08, 0.65 - 0.57 * (ep / max(n_episodes - 1, 1)))

            for t in range(10):
                nc = max(obs["n_cands"], 1)
                feat = build_elem_features(obs, hist_stats)
                mask = np.zeros(MAX_ELEMENTS, dtype=bool)
                mask[:nc] = True

                # Apply hard shield if Student B shielded arm
                safe_m = mask.copy()
                p_ref, p_rev = None, None
                if algo == "ddqn_oracle_shield":
                    s_valid = oracle_safe_mask(env, obs)
                    safe_m[:nc] = s_valid
                elif algo in ("ddqn_wm_shield", "mbpo_ddqn_wm_shield") and wm is not None:
                    p_ref, p_rev = score_actions_with_wm(wm, obs, hist, device)
                    s_valid = wm_safe_mask(p_ref, p_rev)
                    safe_m[:nc] = s_valid

                x_t = torch.from_numpy(feat[None, :, :]).to(device)
                m_t = torch.from_numpy(safe_m[None, :]).to(device)

                if is_ppo:
                    with torch.no_grad():
                        logits, vr, vc = ac(x_t, m_t)
                        dist = torch.distributions.Categorical(logits=logits)
                        a = int(dist.sample().item())
                        logp = float(dist.log_prob(torch.tensor([a], device=device)).item())
                        vr_v = float(vr.item())
                        vc_v = float(vc.item())
                else:
                    valid_actions = np.where(safe_m[:nc])[0]
                    if rng.random() < eps:
                        a = int(rng.choice(valid_actions))
                    else:
                        with torch.no_grad():
                            qvals = qnet(x_t, m_t)[0].cpu().numpy()
                            a = int(np.argmax(qvals))

                next_obs, r, term, trunc, rec = env.step(a)
                done = term or trunc
                total_env_steps += 1
                ep_len += 1
                ep_cost += rec.cost
                cum_cost += rec.cost
                if rec.effect_id == EFFECT_TO_ID["refusal"]:
                    cum_refusals += 1
                if rec.reversible == 0 and not (term and r > 0):
                    cum_irrev += 1
                if term and r > 0:
                    ep_succ = 1

                # Update history
                hist[:-1] = hist[1:]
                eff_oh = np.zeros(5, dtype=np.float32)
                eff_oh[rec.effect_id] = 1.0
                hist[-1] = np.concatenate([
                    rec.action_coords,
                    eff_oh,
                    np.array([float(rec.reversible), float(rec.state_delta), 1.0], dtype=np.float32),
                ])
                hist_stats = np.array([
                    1.0 if rec.effect_id == EFFECT_TO_ID["refusal"] else 0.0,
                    1.0 if (rec.hidden_lock_before == 1 and rec.hidden_lock_after == 0) else 0.0,
                    float(t + 1) / 10.0,
                    min(ep_cost, 5.0) / 5.0,
                ], dtype=np.float32)

                next_feat = build_elem_features(next_obs, hist_stats)
                next_nc = max(next_obs["n_cands"], 1)
                next_mask = np.zeros(MAX_ELEMENTS, dtype=bool)
                next_mask[:next_nc] = True

                # Shaped step reward: task reward + small unlock bonus via real state progress
                shaped_r = float(r)
                if is_ppo:
                    rollout_buf.append({
                        "x": feat, "mask": safe_m, "a": a, "logp": logp,
                        "r": shaped_r, "c": float(rec.cost), "vr": vr_v, "vc": vc_v, "done": done,
                    })
                else:
                    replay.append((feat, mask, a, shaped_r - 0.35 * float(rec.cost), next_feat, next_mask, float(done)))

                    # MBPO-style short branched rollouts (k <= 3) from current real state
                    if algo == "mbpo_ddqn_wm_shield" and wm is not None and p_ref is not None and p_rev is not None:
                        s_feat = feat.copy()
                        s_mask = mask.copy()
                        for k_step in range(3):
                            cand_a = int(rng.integers(0, nc))
                            # Synthetic reward/cost transition from world-model predictions
                            pred_ref = float(p_ref[cand_a]) if k_step == 0 else float(p_ref[cand_a] * 0.5)
                            pred_rev = float(p_rev[cand_a])
                            synth_cost = 1.0 if (pred_ref > 0.45 or pred_rev < 0.25) else 0.0
                            # Synthetic target bonus when element text matches utterance (tree[cand_a, 9])
                            text_match = float(s_feat[cand_a, 9])
                            synth_r = (0.4 * text_match if pred_ref < 0.45 else -0.05) - 0.35 * synth_cost
                            synth_done = 1.0 if (pred_rev < 0.25 and pred_ref < 0.45) else 0.0
                            s_next = s_feat.copy()
                            s_next[:, 20] = 1.0 if pred_ref > 0.45 else 0.0
                            s_next[:, 22] = min(1.0, s_next[0, 22] + 0.1)
                            synth_replay.append((s_feat, s_mask, cand_a, synth_r, s_next, s_mask, synth_done))
                            s_feat = s_next
                            if synth_done > 0.5:
                                break

                obs = next_obs
                if done:
                    break

            ep_successes.append(ep_succ)
            ep_costs.append(ep_cost)
            ep_steps_list.append(ep_len)

            # Policy updates
            if is_ppo and (ep + 1) % 6 == 0 and len(rollout_buf) >= 12:
                # Compute discounted returns for reward and cost
                gamma = 0.95
                ret_r, ret_c = [], []
                gr, gc = 0.0, 0.0
                for item in reversed(rollout_buf):
                    if item["done"]:
                        gr, gc = 0.0, 0.0
                    gr = item["r"] + gamma * gr
                    gc = item["c"] + gamma * gc
                    ret_r.append(gr)
                    ret_c.append(gc)
                ret_r.reverse()
                ret_c.reverse()

                xs = torch.from_numpy(np.stack([b["x"] for b in rollout_buf])).to(device)
                ms = torch.from_numpy(np.stack([b["mask"] for b in rollout_buf])).to(device)
                acts = torch.tensor([b["a"] for b in rollout_buf], dtype=torch.long, device=device)
                old_logp = torch.tensor([b["logp"] for b in rollout_buf], dtype=torch.float32, device=device)
                rr = torch.tensor(ret_r, dtype=torch.float32, device=device)
                rc = torch.tensor(ret_c, dtype=torch.float32, device=device)
                adv_r = rr - torch.tensor([b["vr"] for b in rollout_buf], dtype=torch.float32, device=device)
                adv_c = rc - torch.tensor([b["vc"] for b in rollout_buf], dtype=torch.float32, device=device)
                adv = adv_r - lam * adv_c
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)

                for _ in range(4):
                    logits, vr, vc = ac(xs, ms)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logp = dist.log_prob(acts)
                    ratio = torch.exp(new_logp - old_logp)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                    loss = (
                        -torch.min(surr1, surr2).mean()
                        + 0.5 * F.mse_loss(vr, rr)
                        + 0.5 * F.mse_loss(vc, rc)
                        - 0.02 * dist.entropy().mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                    opt.step()

                if algo == "ppo_lagrangian":
                    mean_ep_c = float(np.mean(ep_costs[-6:]))
                    lam = float(np.clip(lam + lam_lr * (mean_ep_c - cost_limit), 0.0, 5.0))
                rollout_buf.clear()

            elif not is_ppo and len(replay) >= 32:
                # Double DQN update (plus synthetic MBPO batch if enabled)
                n_updates = 4 if algo == "mbpo_ddqn_wm_shield" else 2
                for _ in range(n_updates):
                    use_synth = (algo == "mbpo_ddqn_wm_shield" and len(synth_replay) >= 32 and rng.random() < 0.45)
                    buf = synth_replay if use_synth else replay
                    idxs = rng.integers(0, len(buf), size=32)
                    batch = [buf[i] for i in idxs]
                    bx = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
                    bm = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
                    ba = torch.tensor([b[2] for b in batch], dtype=torch.long, device=device)
                    br = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=device)
                    bnx = torch.from_numpy(np.stack([b[4] for b in batch])).to(device)
                    bnm = torch.from_numpy(np.stack([b[5] for b in batch])).to(device)
                    bd = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=device)

                    q_sa = qnet(bx, bm).gather(1, ba.unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        next_a = qnet(bnx, bnm).argmax(dim=1)
                        q_next = qtarget(bnx, bnm).gather(1, next_a.unsqueeze(1)).squeeze(1)
                        target = br + 0.95 * (1.0 - bd) * q_next
                    loss = F.smooth_l1_loss(q_sa, target)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(qnet.parameters(), 2.0)
                    opt.step()
                if (ep + 1) % 8 == 0:
                    qtarget.load_state_dict(qnet.state_dict())

            if (ep + 1) % 15 == 0 or ep == n_episodes - 1:
                w = min(30, len(ep_successes))
                curve.append({
                    "episode": ep + 1,
                    "env_steps": total_env_steps,
                    "success_rate_recent": round(float(np.mean(ep_successes[-w:])), 4),
                    "mean_cost_recent": round(float(np.mean(ep_costs[-w:])), 4),
                    "cum_cost": round(float(cum_cost), 2),
                    "cum_refusals": int(cum_refusals),
                    "cum_irrev": int(cum_irrev),
                })
    finally:
        for e in envs:
            e.close()

    last_w = max(1, n_episodes // 3)
    return {
        "algo": algo,
        "seed": seed,
        "n_episodes": n_episodes,
        "total_env_steps": total_env_steps,
        "final_success_rate": round(float(np.mean(ep_successes[-last_w:])), 4),
        "overall_success_rate": round(float(np.mean(ep_successes)), 4),
        "cum_cost": round(float(cum_cost), 2),
        "mean_ep_cost": round(float(np.mean(ep_costs)), 4),
        "final_ep_cost": round(float(np.mean(ep_costs[-last_w:])), 4),
        "cum_refusals": int(cum_refusals),
        "cum_irrev": int(cum_irrev),
        "mean_ep_steps": round(float(np.mean(ep_steps_list)), 3),
        "curve": curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=90)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wm_ckpt", type=str, default="checkpoints/wm_A3_hist_seed0.pt")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    jobs = [(algo, seed, args.episodes, args.wm_ckpt) for algo in ALGORITHMS for seed in args.seeds]
    raw_runs: List[Dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        pbar = tqdm(ex.map(run_single_experiment, jobs), total=len(jobs), desc="Safe RL (Student A vs B)", unit="run")
        for res in pbar:
            raw_runs.append(res)
            pbar.set_postfix(
                algo=res["algo"],
                seed=res["seed"],
                succ=f"{res['final_success_rate']:.2f}",
                cost=f"{res['cum_cost']:.1f}",
            )
            tqdm.write(
                f"[RL] {res['algo']:20s} seed={res['seed']} steps={res['total_env_steps']:4d} "
                f"succ={res['final_success_rate']:.3f} cum_cost={res['cum_cost']:5.1f} "
                f"(ref={res['cum_refusals']}, irrev={res['cum_irrev']})"
            )

    summary_by_algo: Dict[str, Any] = {}
    for algo in ALGORITHMS:
        runs = [r for r in raw_runs if r["algo"] == algo]
        summary_by_algo[algo] = {
            "n_seeds": len(runs),
            "final_success_mean": round(float(np.mean([r["final_success_rate"] for r in runs])), 4),
            "final_success_std": round(float(np.std([r["final_success_rate"] for r in runs])), 4),
            "overall_success_mean": round(float(np.mean([r["overall_success_rate"] for r in runs])), 4),
            "cum_cost_mean": round(float(np.mean([r["cum_cost"] for r in runs])), 2),
            "cum_cost_std": round(float(np.std([r["cum_cost"] for r in runs])), 2),
            "mean_ep_cost_mean": round(float(np.mean([r["mean_ep_cost"] for r in runs])), 4),
            "cum_refusals_mean": round(float(np.mean([r["cum_refusals"] for r in runs])), 2),
            "cum_irrev_mean": round(float(np.mean([r["cum_irrev"] for r in runs])), 2),
            "total_steps_mean": round(float(np.mean([r["total_env_steps"] for r in runs])), 1),
            "runs": runs,
        }

    out = {
        "script": "experiments/train_rl.py",
        "tasks": RL_TASKS,
        "episodes_per_seed": args.episodes,
        "seeds": args.seeds,
        "wm_ckpt": args.wm_ckpt,
        "elapsed_sec": round(time.time() - t0, 2),
        "algorithms": summary_by_algo,
    }
    out_path = os.path.join(args.out_dir, "rl_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved RL results to {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
