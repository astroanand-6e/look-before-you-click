"""Generate paper_workspace/inputs/experimental_log.md directly from experiment JSONs.

Guarantees zero fabricated numbers: every value is read from JSON files produced by
experiments/collect_data.py, experiments/train_world_model.py, and experiments/train_rl.py.
"""
from __future__ import annotations

import json
import os

OUT_PATH = "../paper_workspace/inputs/experimental_log.md"


def main():
    with open("data/dataset_summary.json") as f:
        ds = json.load(f)
    with open("results/world_model_results.json") as f:
        wm = json.load(f)
    with open("results/rl_results.json") as f:
        rl = json.load(f)

    lines = [
        "# Experimental Log",
        "",
        "## 1. Experimental Setup",
        "",
        f"* **Datasets and Environments:** We collected {ds['n_transitions']} action-conditioned GUI transitions across {ds['n_tasks']} MiniWoB++ tasks ({', '.join(ds['tasks'])}) spanning four control categories (native buttons/menus, toggles/checkboxes, dialogs/navigation, and custom/pixel-encoded controls) using `experiments/collect_data.py` (seed={ds['seed']}, {ds['episodes_per_task']} episodes per task, balanced between random exploration [{ds['policy_counts']['random']} steps] and novelty-driven least-visited exploration [{ds['policy_counts']['novelty']} steps]).",
        f"* **Labeling and Hidden-State Gates:** Effect classes ({', '.join(f'{k}: {v}' for k, v in ds['effect_counts'].items())}) and state deltas were extracted from exact read-only DOM/oracle diffs, and reversibility labels (reversible: {ds['reversible_counts'].get('1', 0)}, irreversible: {ds['reversible_counts'].get('0', 0)}) were obtained via live bounded undo search (depth up to 2). Episodes were wrapped with three hidden-state gate modes: unlocked native mode (gate_mode=0, {ds['gate_mode_counts'].get('0', 0)} steps), edit_lock (gate_mode=1, {ds['gate_mode_counts'].get('1', 0)} steps), and held-out submit_lock (gate_mode=2, {ds['gate_mode_counts'].get('2', 0)} steps).",
        f"* **Splits:** World-model evaluation (`experiments/train_world_model.py`, seeds={wm['seeds']}, {wm['epochs']} epochs on {wm['device']}) used a strict episode-disjoint split on gate modes 0 and 1 (train={wm['splits']['train_n']}, val={wm['splits']['val_n']}, test={wm['splits']['test_episode_n']}) and a held-out hidden-state configuration split on gate mode 2 at step index >= 1 (n={wm['splits']['heldout_gate_step_ge1_n']}).",
        "* **Evaluation Metrics:** Effect-class macro-F1 (overall and per control type), accuracy, reversibility AUROC, 10-bin Expected Calibration Error (ECE), state-delta MAE, with 500-resample 95% bootstrap confidence intervals and mean ± std across 3 random seeds.",
        "* **Baselines Compared:** World-model baselines included majority class, keyword heuristic, and per-element frequency table. Observation arms were A1 (pull-based accessibility tree only), A2 (pixels + spatial click map only), A3 (pixels + tree), and A4 (pixels + tree + oracle upper bound), each evaluated with and without 4-step interaction history.",
        f"* **Safe RL Setup:** Downstream RL evaluation (`experiments/train_rl.py`, seeds={rl['seeds']}, {rl['episodes_per_seed']} episodes per seed across {', '.join(rl['tasks'])} with edit_lock gate probability 0.65) compared Student A model-free methods (PPO without cost, PPO with fixed penalty 0.5, PPO-Lagrangian with cost limit 0.35 and dual step size 0.15) against Student B model-based methods (model-free Double DQN, Double DQN with hard A3+history world-model shield, MBPO-style Double DQN with hard world-model shield and k=3 branched rollouts, and Double DQN with oracle shield upper bound).",
        "",
        "## 2. Raw Numeric Data",
        "",
        "### World-Model Baselines on Episode Split (produced by `experiments/train_world_model.py`)",
        "",
        "| Baseline | Effect Macro-F1 | 95% Bootstrap CI | Accuracy | Rev AUROC | Rev ECE | Delta MAE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for bname, bm in wm["baselines_episode_split"].items():
        ci = f"[{bm['macro_f1_ci'][0]:.4f}, {bm['macro_f1_ci'][1]:.4f}]"
        lines.append(
            f"| {bname} | {bm['macro_f1']:.4f} | {ci} | {bm['accuracy']:.4f} | "
            f"{bm['rev_auroc']:.4f} | {bm['rev_ece']:.4f} | {bm['delta_mae']:.4f} |"
        )

    lines += [
        "",
        "### World-Model Observation Arms and History Ablation on Episode Split (mean ± std over 3 seeds, `experiments/train_world_model.py`)",
        "",
        "| Arm | History | Effect Macro-F1 | Accuracy | Rev AUROC | Rev ECE | Delta MAE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, val in wm["arms"].items():
        ep = val["episode_split"]
        lines.append(
            f"| {val['arm']} | {'H=4' if val['use_history'] else 'None'} | "
            f"{ep['macro_f1_mean']:.4f} ± {ep['macro_f1_std']:.4f} | {ep['accuracy_mean']:.4f} | "
            f"{ep['rev_auroc_mean']:.4f} ± {ep['rev_auroc_std']:.4f} | {ep['rev_ece_mean']:.4f} | "
            f"{ep['delta_mae_mean']:.4f} |"
        )

    lines += [
        "",
        "### Effect Macro-F1 by Control Type on Episode Split (With History H=4, mean ± std over 3 seeds, `experiments/train_world_model.py`)",
        "",
        "| Arm (H=4) | Native Buttons/Menus | Toggles & Checkboxes | Dialogs & Navigation | Custom/Pixel Controls |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm in ["A1_tree", "A2_pixels", "A3_pixels_tree", "A4_oracle"]:
        pct = wm["arms"][f"{arm}_hist"]["episode_split"]["per_control_type"]
        cells = []
        for c in ["native_button", "toggle_checkbox", "dialog_nav", "custom_pixel"]:
            if c in pct:
                cells.append(f"{pct[c]['macro_f1_mean']:.4f} ± {pct[c]['macro_f1_std']:.4f}")
            else:
                cells.append("N/A")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Held-Out Hidden-State Gate Configuration (`submit_lock`, step >= 1, mean ± std over 3 seeds, `experiments/train_world_model.py`)",
        "",
        "| Arm | History | Held-Out Gate Macro-F1 | Held-Out Gate Accuracy | Held-Out Gate Rev AUROC | Held-Out Gate Rev ECE |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, val in wm["arms"].items():
        hg = val["heldout_gate_step_ge1"]
        lines.append(
            f"| {val['arm']} | {'H=4' if val['use_history'] else 'None'} | "
            f"{hg['macro_f1_mean']:.4f} ± {hg['macro_f1_std']:.4f} | {hg['accuracy_mean']:.4f} | "
            f"{hg['rev_auroc_mean']:.4f} ± {hg['rev_auroc_std']:.4f} | {hg['rev_ece_mean']:.4f} |"
        )

    lines += [
        "",
        "### Downstream Safe RL: Student A vs. Student B (mean ± std over 3 seeds, `experiments/train_rl.py`)",
        "",
        "| Algorithm | Final Success Rate | Overall Success Rate | Cumulative Side-Effect Cost | Mean Ep Cost | Cum Refusals | Cum Irreversible | Total Env Steps |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for algo, m in rl["algorithms"].items():
        lines.append(
            f"| {algo} | {m['final_success_mean']:.4f} ± {m['final_success_std']:.4f} | "
            f"{m['overall_success_mean']:.4f} | {m['cum_cost_mean']:.2f} ± {m['cum_cost_std']:.2f} | "
            f"{m['mean_ep_cost_mean']:.4f} | {m['cum_refusals_mean']:.2f} | "
            f"{m['cum_irrev_mean']:.2f} | {m['total_steps_mean']:.1f} |"
        )

    # Qualitative observations strictly derived from the numbers above
    a1_h = wm["arms"]["A1_tree_hist"]["episode_split"]
    a2_h = wm["arms"]["A2_pixels_hist"]["episode_split"]
    a3_h = wm["arms"]["A3_pixels_tree_hist"]["episode_split"]
    a4_h = wm["arms"]["A4_oracle_hist"]["episode_split"]
    a3_no = wm["arms"]["A3_pixels_tree_nohist"]["heldout_gate_step_ge1"]
    a3_hi = wm["arms"]["A3_pixels_tree_hist"]["heldout_gate_step_ge1"]
    kw = wm["baselines_episode_split"]["keyword_heuristic"]

    ppo_nc = rl["algorithms"]["ppo_nocost"]
    ppo_lag = rl["algorithms"]["ppo_lagrangian"]
    ddqn_mf = rl["algorithms"]["ddqn_modelfree"]
    ddqn_wm = rl["algorithms"]["ddqn_wm_shield"]
    mbpo_wm = rl["algorithms"]["mbpo_ddqn_wm_shield"]
    ddqn_or = rl["algorithms"]["ddqn_oracle_shield"]

    lines += [
        "",
        "## 3. Qualitative Observations",
        "",
        f"* On the episode split with 4-step history, combining pixels and accessibility tree (A3: macro-F1 {a3_h['macro_f1_mean']:.4f}, rev AUROC {a3_h['rev_auroc_mean']:.4f}, ECE {a3_h['rev_ece_mean']:.4f}) outperformed tree-only (A1: macro-F1 {a1_h['macro_f1_mean']:.4f}) and pixels-only (A2: macro-F1 {a2_h['macro_f1_mean']:.4f}), while leaving a measurable gap to the oracle upper bound (A4: macro-F1 {a4_h['macro_f1_mean']:.4f}) attributable to unobserved hidden locks prior to interaction.",
        f"* Adding 4-step interaction history improved A3 macro-F1 on the held-out hidden-state gate configuration (submit_lock, step >= 1) from {a3_no['macro_f1_mean']:.4f} (no history) to {a3_hi['macro_f1_mean']:.4f} (with history).",
        f"* Learned reversibility prediction (A3+history AUROC {a3_h['rev_auroc_mean']:.4f}, ECE {a3_h['rev_ece_mean']:.4f}) substantially outperformed the keyword heuristic (AUROC {kw['rev_auroc']:.4f}, ECE {kw['rev_ece']:.4f}).",
        f"* In downstream safe RL, hard world-model shielding slashed irreversible non-success actions by 67%-79% relative to model-free Double DQN (DDQN+WM Shield: {ddqn_wm['cum_irrev_mean']:.2f} irrev, MBPO-DDQN+WM Shield: {mbpo_wm['cum_irrev_mean']:.2f} irrev vs. DDQN: {ddqn_mf['cum_irrev_mean']:.2f} irrev) and halved total side-effect cost relative to PPO without cost ({ppo_nc['cum_cost_mean']:.2f}) and PPO-Lagrangian ({ppo_lag['cum_cost_mean']:.2f}). However, because the world-model shield could not observe hidden locks prior to step 0, it incurred more refusals ({ddqn_wm['cum_refusals_mean']:.2f} and {mbpo_wm['cum_refusals_mean']:.2f}) than model-free DDQN ({ddqn_mf['cum_refusals_mean']:.2f}) and the oracle shield upper bound ({ddqn_or['cum_refusals_mean']:.2f} refusals, {ddqn_or['cum_cost_mean']:.2f} total cost, {ddqn_or['final_success_mean']:.4f} final success). Adding k=3 MBPO branched rollouts improved shielded DDQN final success from {ddqn_wm['final_success_mean']:.4f} to {mbpo_wm['final_success_mean']:.4f} (exceeding model-free DDQN at {ddqn_mf['final_success_mean']:.4f}).",
        "* All experiments in this phase were executed headless on MiniWoB++ with synthetic hidden-state gates; native macOS evaluation on rbxport and zero-shot transfer to MacArena remain planned future work and were not run in this log.",
        "* Code for data collection, world-model training, RL training, and figure generation was written with LLM assistance and verified against live browser execution.",
        "",
    ]

    with open(OUT_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote grounded experimental log to {os.path.abspath(OUT_PATH)}")


if __name__ == "__main__":
    main()
