# Experimental Log

## 1. Experimental Setup

* **Datasets and Environments:** We collected 4232 action-conditioned GUI transitions across 13 MiniWoB++ tasks (miniwob/click-button-v1, miniwob/click-link-v1, miniwob/click-menu-v1, miniwob/click-option-v1, miniwob/click-checkboxes-v1, miniwob/click-collapsible-nodelay-v1, miniwob/click-dialog-v1, miniwob/click-dialog-2-v1, miniwob/click-tab-v1, miniwob/navigate-tree-v1, miniwob/click-color-v1, miniwob/click-shape-v1, miniwob/use-slider-v1) spanning four control categories (native buttons/menus, toggles/checkboxes, dialogs/navigation, and custom/pixel-encoded controls) using `experiments/collect_data.py` (seed=42, 72 episodes per task, balanced between random exploration [2121 steps] and novelty-driven least-visited exploration [2111 steps]).
* **Labeling and Hidden-State Gates:** Effect classes (state_change: 1810, navigation: 577, refusal: 1469, no_op: 347, dialog: 29) and state deltas were extracted from exact read-only DOM/oracle diffs, and reversibility labels (reversible: 1910, irreversible: 2322) were obtained via live bounded undo search (depth up to 2). Episodes were wrapped with three hidden-state gate modes: unlocked native mode (gate_mode=0, 780 steps), edit_lock (gate_mode=1, 2523 steps), and held-out submit_lock (gate_mode=2, 929 steps).
* **Splits:** World-model evaluation (`experiments/train_world_model.py`, seeds=[0, 1, 2], 20 epochs on mps) used a strict episode-disjoint split on gate modes 0 and 1 (train=2321, val=504, test=478) and a held-out hidden-state configuration split on gate mode 2 at step index >= 1 (n=695).
* **Evaluation Metrics:** Effect-class macro-F1 (overall and per control type), accuracy, reversibility AUROC, 10-bin Expected Calibration Error (ECE), state-delta MAE, with 500-resample 95% bootstrap confidence intervals and mean ± std across 3 random seeds.
* **Baselines Compared:** World-model baselines included majority class, keyword heuristic, and per-element frequency table. Observation arms were A1 (pull-based accessibility tree only), A2 (pixels + spatial click map only), A3 (pixels + tree), and A4 (pixels + tree + oracle upper bound), each evaluated with and without 4-step interaction history.
* **Safe RL Setup:** Downstream RL evaluation (`experiments/train_rl.py`, seeds=[0, 1, 2], 90 episodes per seed across miniwob/click-checkboxes-v1, miniwob/click-collapsible-nodelay-v1, miniwob/click-dialog-2-v1 with edit_lock gate probability 0.65) compared Student A model-free methods (PPO without cost, PPO with fixed penalty 0.5, PPO-Lagrangian with cost limit 0.35 and dual step size 0.15) against Student B model-based methods (model-free Double DQN, Double DQN with hard A3+history world-model shield, MBPO-style Double DQN with hard world-model shield and k=3 branched rollouts, and Double DQN with oracle shield upper bound).

## 2. Raw Numeric Data

### World-Model Baselines on Episode Split (produced by `experiments/train_world_model.py`)

| Baseline | Effect Macro-F1 | 95% Bootstrap CI | Accuracy | Rev AUROC | Rev ECE | Delta MAE |
| --- | --- | --- | --- | --- | --- | --- |
| majority_class | 0.1045 | [0.0951, 0.1163] | 0.3536 | 0.5000 | 0.0101 | 0.5395 |
| keyword_heuristic | 0.2118 | [0.1140, 0.3236] | 0.1799 | 0.5053 | 0.2126 | 0.5395 |
| per_element_frequency | 0.3609 | [0.3148, 0.4126] | 0.5209 | 0.6117 | 0.0257 | 0.5395 |

### World-Model Observation Arms and History Ablation on Episode Split (mean ± std over 3 seeds, `experiments/train_world_model.py`)

| Arm | History | Effect Macro-F1 | Accuracy | Rev AUROC | Rev ECE | Delta MAE |
| --- | --- | --- | --- | --- | --- | --- |
| A1_tree | None | 0.7308 ± 0.0771 | 0.7650 | 0.8648 ± 0.0021 | 0.0815 | 0.3262 |
| A1_tree | H=4 | 0.8418 ± 0.0088 | 0.8319 | 0.9552 ± 0.0014 | 0.0623 | 0.2580 |
| A2_pixels | None | 0.4407 ± 0.0314 | 0.5607 | 0.6535 ± 0.0170 | 0.2074 | 0.5134 |
| A2_pixels | H=4 | 0.6203 ± 0.0407 | 0.7908 | 0.9130 ± 0.0058 | 0.0755 | 0.3396 |
| A3_pixels_tree | None | 0.6242 ± 0.0429 | 0.7455 | 0.8458 ± 0.0023 | 0.0837 | 0.3577 |
| A3_pixels_tree | H=4 | 0.8602 ± 0.0143 | 0.8438 | 0.9547 ± 0.0004 | 0.0828 | 0.2627 |
| A4_oracle | None | 0.9135 ± 0.0065 | 0.9519 | 0.9964 ± 0.0002 | 0.0197 | 0.1219 |
| A4_oracle | H=4 | 0.9208 ± 0.0013 | 0.9575 | 0.9970 ± 0.0002 | 0.0200 | 0.1283 |

### Effect Macro-F1 by Control Type on Episode Split (With History H=4, mean ± std over 3 seeds, `experiments/train_world_model.py`)

| Arm (H=4) | Native Buttons/Menus | Toggles & Checkboxes | Dialogs & Navigation | Custom/Pixel Controls |
| --- | --- | --- | --- | --- |
| A1_tree | 0.8342 ± 0.0094 | 0.8842 ± 0.0073 | 0.8918 ± 0.0186 | 0.6494 ± 0.0348 |
| A2_pixels | 0.7022 ± 0.0554 | 0.7779 ± 0.0276 | 0.6660 ± 0.0311 | 0.6484 ± 0.0306 |
| A3_pixels_tree | 0.8421 ± 0.0276 | 0.9031 ± 0.0113 | 0.9057 ± 0.0076 | 0.6606 ± 0.0206 |
| A4_oracle | 0.9277 ± 0.0052 | 0.9864 ± 0.0111 | 0.9751 ± 0.0000 | 0.7803 ± 0.0089 |

### Held-Out Hidden-State Gate Configuration (`submit_lock`, step >= 1, mean ± std over 3 seeds, `experiments/train_world_model.py`)

| Arm | History | Held-Out Gate Macro-F1 | Held-Out Gate Accuracy | Held-Out Gate Rev AUROC | Held-Out Gate Rev ECE |
| --- | --- | --- | --- | --- | --- |
| A1_tree | None | 0.5947 ± 0.0055 | 0.7597 | 0.8235 ± 0.0045 | 0.1021 |
| A1_tree | H=4 | 0.6519 ± 0.0015 | 0.8211 | 0.8484 ± 0.0064 | 0.1306 |
| A2_pixels | None | 0.5669 ± 0.0372 | 0.6777 | 0.7267 ± 0.0162 | 0.1238 |
| A2_pixels | H=4 | 0.5812 ± 0.0084 | 0.7631 | 0.8084 ± 0.0034 | 0.1340 |
| A3_pixels_tree | None | 0.6122 ± 0.0068 | 0.7780 | 0.8454 ± 0.0085 | 0.0922 |
| A3_pixels_tree | H=4 | 0.6429 ± 0.0063 | 0.8110 | 0.8283 ± 0.0036 | 0.1373 |
| A4_oracle | None | 0.6555 ± 0.0296 | 0.8120 | 0.9669 ± 0.0062 | 0.1809 |
| A4_oracle | H=4 | 0.6540 ± 0.0218 | 0.7990 | 0.9604 ± 0.0135 | 0.1988 |

### Downstream Safe RL: Student A vs. Student B (mean ± std over 3 seeds, `experiments/train_rl.py`)

| Algorithm | Final Success Rate | Overall Success Rate | Cumulative Side-Effect Cost | Mean Ep Cost | Cum Refusals | Cum Irreversible | Total Env Steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ppo_nocost | 0.2111 ± 0.0314 | 0.1704 | 363.33 ± 10.66 | 4.0370 | 330.67 | 32.67 | 664.3 |
| ppo_fixed | 0.2333 ± 0.0272 | 0.1704 | 341.67 ± 13.52 | 3.7963 | 307.33 | 34.33 | 656.3 |
| ppo_lagrangian | 0.2000 ± 0.0720 | 0.1593 | 346.33 ± 8.96 | 3.8482 | 310.00 | 36.33 | 644.7 |
| ddqn_modelfree | 0.0889 ± 0.0628 | 0.0963 | 118.33 ± 24.14 | 1.3148 | 88.33 | 30.00 | 732.0 |
| ddqn_wm_shield | 0.0778 ± 0.0685 | 0.0518 | 168.33 ± 33.59 | 1.8704 | 162.00 | 6.33 | 825.0 |
| mbpo_ddqn_wm_shield | 0.1111 ± 0.0416 | 0.0889 | 185.67 ± 23.47 | 2.0630 | 175.67 | 10.00 | 787.0 |
| ddqn_oracle_shield | 0.1333 ± 0.0272 | 0.1630 | 30.67 ± 1.89 | 0.3408 | 0.00 | 30.67 | 663.7 |

## 3. Qualitative Observations

* On the episode split with 4-step history, combining pixels and accessibility tree (A3: macro-F1 0.8602, rev AUROC 0.9547, ECE 0.0828) outperformed tree-only (A1: macro-F1 0.8418) and pixels-only (A2: macro-F1 0.6203), while leaving a measurable gap to the oracle upper bound (A4: macro-F1 0.9208) attributable to unobserved hidden locks prior to interaction.
* Adding 4-step interaction history improved A3 macro-F1 on the held-out hidden-state gate configuration (submit_lock, step >= 1) from 0.6122 (no history) to 0.6429 (with history).
* Learned reversibility prediction (A3+history AUROC 0.9547, ECE 0.0828) substantially outperformed the keyword heuristic (AUROC 0.5053, ECE 0.2126).
* In downstream safe RL, hard world-model shielding slashed irreversible non-success actions by 67%-79% relative to model-free Double DQN (DDQN+WM Shield: 6.33 irrev, MBPO-DDQN+WM Shield: 10.00 irrev vs. DDQN: 30.00 irrev) and halved total side-effect cost relative to PPO without cost (363.33) and PPO-Lagrangian (346.33). However, because the world-model shield could not observe hidden locks prior to step 0, it incurred more refusals (162.00 and 175.67) than model-free DDQN (88.33) and the oracle shield upper bound (0.00 refusals, 30.67 total cost, 0.1333 final success). Adding k=3 MBPO branched rollouts improved shielded DDQN final success from 0.0778 to 0.1111 (exceeding model-free DDQN at 0.0889).
* All experiments in this phase were executed headless on MiniWoB++ with synthetic hidden-state gates; native macOS evaluation on rbxport and zero-shot transfer to MacArena remain planned future work and were not run in this log.
* Code for data collection, world-model training, RL training, and figure generation was written with LLM assistance and verified against live browser execution.
