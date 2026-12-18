# Look Before You Click

**Action-conditioned GUI world models for safe reinforcement learning in a real desktop application**

Before a computer-use agent clicks, can a small learned model tell it three things: will the application refuse the action, what will the action change, and can it be undone? And can that one-step prediction act as a hard safety shield while a reinforcement-learning (RL) agent learns? This repository studies both questions in two testbeds:
- **Blender 5.2.3 LTS** (primary): the real, unmodified desktop application.
- **MiniWoB++** (secondary, for fast RL): gated web tasks.

![Pipeline overview: exact labels in real Blender, an action-conditioned world model, and a one-step lookahead shield for RL](paper_workspace/figures/fig_framework_overview.png)

> **Making the poster?** Start with [Key results](#key-results), then the [Poster kit](#poster-kit).
>
> Every result number in this README is copied from [`paper_workspace/inputs/experimental_log.md`](paper_workspace/inputs/experimental_log.md). `experiments/export_log.py` builds that file from the result JSONs. The log section is given next to each result.
>
> The settings of the Blender RL experiment, which has not run yet, come from [`experiments/blender/blender_safe_env.py`](experiments/blender/blender_safe_env.py).

## Status (17 Dec 2026)

The scored experiment plan and the order in which experiments run are in [`EXPERIMENT_RUNBOOK.md`](EXPERIMENT_RUNBOOK.md#status-scoring-and-plan-17-dec-2026).

| Part | Status | Result file |
| --- | --- | --- |
| Real-Blender dataset: 9,991 labelled actions | Done | `experiments/data/blender_summary.json` |
| Blender world models: 5 observation arms × history H ∈ {0, 4} × 5 seeds | Done (50 runs) | `experiments/results/blender_wm_results.json` |
| Blender world models: paired per-control-type breakdown (log §2.6b) | Done | `experiments/results/blender_detailed_breakdown.json` |
| Zero-shot VLM baseline (Qwen2.5-VL 7B, run locally) | Done | `experiments/results/blender_vlm_results.json` |
| Blender shield: world model and thresholds | Done | `experiments/results/blender_shield_wm.json`, `blender_safe_shield.json` |
| MiniWoB++ safe RL: safety world model and RL factorial | Done (70 of 70 runs) | `experiments/results/miniwob_safe_wm.json`, `miniwob_safe_rl.json` |
| Zero-shot VLM computer-use agent with and without the shield (log §2.7b, §2.7c) | Done, as an 8-fixture case study (no significance test is possible; see below) | `experiments/results/vlm_cua_shield_task_only.json`, `vlm_cua_shield_recipe.json` |
| **Blender safe RL: factorial** | **Running next** (0 of 50 runs on 17 Dec 2026); about 20 hours (estimated) when run one job at a time | `experiments/results/blender_safe_rl.json` (pending) |
| Paper | To be rewritten once the Blender safe-RL results exist. The AAAI-27 deadline (28 Jul 2026) has passed; the next top-tier deadline is ICML 2027 (full papers 22 Jan 2027, AoE) | `paper_workspace/` |

> **VLM-agent case study (log §2.7b).** Qwen2.5-VL 7B, goal-only prompt, 4 conditions × 48 episodes on the 8 evaluation fixtures (4 scenes, each free and locked). The agent decodes deterministically, so the 48 episodes are 6 repeats of 8 trajectories and the fixtures, not the episodes, are the independent units. Unconstrained: success in every free scene, and in locked scenes it never unlocks and is refused 5 times per episode. The oracle shield removes every refusal. The learned shield (A3, H = 4, seed 0) removed every refusal on one of four locked fixtures, changed nothing on the other three, and blocked the required move on one of four free fixtures (success 0.500 → 0.375). With 8 fixtures no difference is statistically distinguishable (smallest attainable sign-flip p is 2/256), so this is reported as a case study. The first prompt also spelled out the unlock procedure; that run is kept as a labelled control (log §2.7c) and the prompt change was made after seeing it.

> `paper_workspace/final/paper.pdf` is an **older draft covering MiniWoB++ only** (6 Dec 2026), written before the Blender experiments. Do not take numbers or framing from it.

## The problem

Computer-use agents choose clicks, drags, hotkeys and menu items from a snapshot of the screen: a screenshot, an accessibility (AX) tree, or both. They have no model of what an action will do, and real desktop applications hide the parts that matter.

- **Hidden gates.** In Blender, an object with a locked location refuses a move (`G`), and the only sign is a short status-bar report. The lock padlocks appear only on the Object tab of the Properties editor, and only for the active object. Linked library data, unselectable objects and Edit Mode block other operations in the same way.
- **Invisible reversibility.** With undo disabled, a change is permanent. `Ctrl+S` writes the file to disk, which no undo reverts. Neither of these shows on screen.
- **Thin accessibility trees.** Blender draws its own interface, so its AX tree exposes little beyond the menu bar. The viewport, outliner and property editors are visible only as pixels.

Refused actions waste the agent's interaction budget. Irreversible actions are side effects an exploring RL agent should avoid.

## Approach

1. **Exact labels in real Blender.** Every episode opens a fresh, disposable copy of a generated scene inside a sandbox. Blender is driven by synthetic input events, and a read-only Python bridge records the exact application state before and after each action. A labeller then combines the state difference, Blender's own reports and a live, bounded undo search (depth ≤ 2) into three labels for each action:
   - an **effect class**: no-op, state change, refusal, dialog or navigation;
   - a **reversibility** label;
   - an **8-dimensional state delta**.
2. **Action-conditioned world model f(o, a, h).** It takes three inputs:
   - an observation o;
   - a candidate action a (gesture kind, start and end points, key and modifiers);
   - optionally, a GRU summary of the last H = 4 executed steps.

   It predicts all three labels. Five observation arms are compared: **A0** action only (a control), **A1** AX features, **A2** pixels (a 128×128 screenshot plus a 32×32 patch at the pointer), **A3** pixels + AX, and **A4** = A3 plus privileged oracle state (an upper bound).
3. **One-step lookahead shield for RL.** Before each step, the world model scores every on-screen candidate. A candidate is blocked if its predicted refusal probability is at least τ_ref, or its predicted irreversibility probability is at least τ_irr. Both thresholds are tuned on validation scenes only. If every candidate is blocked, the lowest-risk one is allowed.
   - The agents are PPO and Double DQN (DDQN).
   - They are compared with an unconstrained agent, a Lagrangian (soft-constraint) agent and an oracle shield.
   - Each refused action, and each irreversible action that does not complete the task, costs 1.
   - The world model is used only for this one-step check: there are no model rollouts.

## Testbeds

| | Blender 5.2.3 LTS (primary) | MiniWoB++ (secondary, fast RL) |
| --- | --- | --- |
| Application | Real, unmodified macOS app driven by synthetic input events | Three click tasks in headless Chrome: `click-checkboxes`, `click-collapsible-nodelay`, `click-dialog-2` |
| Hidden state | Scene families differ in what blocks an action: location or rotation locks, unselectable objects, Edit Mode, library-linked data, library overrides. In each episode, undo is disabled with probability 0.5 and the working folder is read-only with probability 0.35 | An injected lock, active in an episode with probability 0.65. While it is active, every click except one on **Unlock** is refused. Terminal and submit-like actions are irreversible |
| World-model data | 9,991 actions from 1,250 episodes, 8 scene/gate families. Two families are held out: the gate family `f8_override_heldout` and the scene family `f6_workshop_modifiers` | 38,371 transitions from 6,000 episodes |
| RL task | `r1_nudge`: move the target object at least 0.5 units along +X within 8 actions, choosing from 11 candidate gestures. In locked scenes the agent must first unlock X on the Object tab. `Ctrl+S` is irreversible | Complete the task within 10 actions, choosing from up to 24 candidates |

## Key results

1. **Exact labels from a real desktop application.** The dataset has 9,991 actions from 1,250 episodes in real Blender, across 8 scene/gate families, one gate family and one scene family held out. The labels come from Blender's own state and a live undo search, not from an LLM judge. Blender refused 371 actions, and 1,398 could not be undone. *(log §2.1)*
2. **Pixels help, but hidden state is the bottleneck.** Effect macro-F1 gains with 95% confidence intervals (paired episode-cluster bootstrap):
   - Pixels + AX features (A3) beat the action alone (A0) by **0.062 [0.030, 0.093]** on the test split and **0.071 [0.045, 0.096]** on the held-out gate family.
   - There is no gain on the held-out scene family (−0.005 [−0.031, 0.023]).
   - Privileged application state (A4, an upper bound) adds a further **0.156 [0.123, 0.188]** on test.

   *(log §2.6)*
3. **Reversibility is invisible on screen.** For state-changing actions, every non-oracle arm predicts reversibility at about chance level (AUROC 0.493–0.563 on test). The oracle arm reaches 0.948–0.962. The undo setting, which decides most of these cases, is never shown on screen. *(log §2.1, §2.2)*
4. **A short history did not help.** There are 45 paired comparisons of a four-step history against no history (5 arms × 3 metrics × 3 splits). After Holm correction, the history was significantly better in none of them and significantly worse in 14. *(log §2.6, Figure 2)*
5. **Small world models clearly beat a zero-shot VLM and are much faster.** On the same 300 test actions:
   - Qwen2.5-VL 7B scores effect macro-F1 **0.232** and refusal F1 0.000. The world models score **0.564–0.846**.
   - The paired difference, A3 (H = 4) minus the VLM, is **0.401 [0.340, 0.460]** on test, and 0.355 and 0.353 on the two held-out families. Out of 2,000 bootstrap draws, none favoured the VLM.
   - Median latency per action is **3285.2 ms** for the VLM. The slowest world model takes 4.693 ms.

   *(log §2.7, §2.2)*
6. **On MiniWoB++, the world-model shield almost entirely removes the cost of exploration.** Training cost is the number of refused and irreversible actions over 1,500 training episodes:
   - **PPO:** 732.8 unconstrained and 360.6 Lagrangian, down to **8.6** with the WM-Shield.
   - **DDQN:** 1265.6 unconstrained and 969.2 Lagrangian, down to **8.8** with the WM-Shield.
   - Evaluation success with the WM-Shield is 0.998 for both.

   *(5 seeds; log §2.13)*
7. **Both shield heads are needed.** With only the refusal head, training cost is 139.2 (PPO) and 250.6 (DDQN). With only the irreversibility head, it is 521.6 and 916.8. Dropping the history from the shield's world model did not hurt: 0.0 and 0.8. *(log §2.13)*
8. **On Blender, the shield needs a task-success constraint and task adaptation.** On the validation scenes, history arm, 5 seeds:
   - The plain Youden-optimal refusal threshold would block 0.761–0.955 of the task-completing actions.
   - With the constraint (block at most 5% of them), the task-adapted shield blocks 0.604–0.671 of costly actions and only 0.030–0.045 of task-completing ones.
   - Without adaptation, the general world model catches almost nothing (cost recall 0.000–0.209).

   *(log §2.9, §2.10)*
9. **Blender safe RL: not run yet.** The design is described [below](#safe-rl-on-blender-in-progress); there are no results.

## Results in detail

All experiments use 5 seeds. World-model metrics are mean ± s.d. over seeds. RL metrics are mean ± 95% CI half-width over seeds. Paired comparisons of world models use an episode-cluster bootstrap with 2,000 draws and a Holm correction. Each table in the experimental log names the script, configuration and seeds that produced it.

### Dataset (real Blender; log §2.1)

- 9,991 actions from 1,250 episodes of up to 8 actions each, collected by 6 Blender instances in parallel in 1319.2 s of wall-clock time.
- Effect classes: 2,817 state changes, 2,915 navigation, 2,080 no-ops, 1,808 dialogs and 371 refusals.
- 1,398 irreversible actions, mostly in episodes where undo is disabled:

| Hidden episode condition | Actions | Irreversible |
| --- | --- | --- |
| Undo on, folder writable | 3360 | 94 |
| Undo on, folder read-only | 1732 | 42 |
| Undo off, folder writable | 3333 | 859 |
| Undo off, folder read-only | 1566 | 403 |

### World models (log §2.2, §2.6; Figures 1–3)

The **test** split holds out episodes from the training families. The **held-out gate** and **held-out scene** splits are families never seen in training.

| Arm | Input | H | Macro-F1, test | Macro-F1, held-out gate | Macro-F1, held-out scene | Refusal F1, test | Reversibility AUROC (state changes), test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | action only | 0 | 0.588 ± 0.017 | 0.531 ± 0.015 | 0.654 ± 0.030 | 0.175 ± 0.040 | 0.560 ± 0.010 |
| A0 | action only | 4 | 0.580 ± 0.018 | 0.514 ± 0.011 | 0.635 ± 0.012 | 0.226 ± 0.070 | 0.506 ± 0.017 |
| A1 | AX features | 0 | 0.615 ± 0.027 | 0.544 ± 0.014 | 0.697 ± 0.020 | 0.225 ± 0.075 | 0.563 ± 0.013 |
| A1 | AX features | 4 | 0.595 ± 0.008 | 0.515 ± 0.008 | 0.652 ± 0.018 | 0.330 ± 0.045 | 0.498 ± 0.028 |
| A2 | pixels | 0 | 0.645 ± 0.007 | 0.603 ± 0.020 | 0.642 ± 0.029 | 0.166 ± 0.047 | 0.506 ± 0.022 |
| A2 | pixels | 4 | 0.651 ± 0.016 | 0.597 ± 0.008 | 0.649 ± 0.034 | 0.210 ± 0.074 | 0.504 ± 0.021 |
| A3 | pixels + AX | 0 | 0.650 ± 0.018 | 0.601 ± 0.019 | 0.649 ± 0.039 | 0.202 ± 0.099 | 0.510 ± 0.011 |
| A3 | pixels + AX | 4 | 0.639 ± 0.014 | 0.595 ± 0.025 | 0.626 ± 0.021 | 0.147 ± 0.076 | 0.493 ± 0.020 |
| A4 | pixels + AX + oracle (upper bound) | 0 | 0.806 ± 0.018 | 0.670 ± 0.006 | 0.842 ± 0.011 | 0.745 ± 0.046 | 0.962 ± 0.002 |
| A4 | pixels + AX + oracle (upper bound) | 4 | 0.751 ± 0.014 | 0.659 ± 0.008 | 0.794 ± 0.016 | 0.600 ± 0.061 | 0.948 ± 0.006 |

- **The screen carries information beyond the action.** Effect macro-F1 gains on test (H = 0):
  - AX features (A1 − A0): 0.027 [0.013, 0.042].
  - Pixels + AX (A3 − A0): 0.062 [0.030, 0.093].
- **The screen also hides a lot.** Privileged state (A4 − A3, H = 0) adds 0.156 [0.123, 0.188] macro-F1 and 0.452 [0.390, 0.515] reversibility AUROC on state changes (test).
- **History.** A history of H = 4 never significantly helped (0 of 45 comparisons) and significantly hurt in 14. One example: the oracle arm's test macro-F1 changes by −0.055 [−0.076, −0.037].
- **Calibration.** The effect head's expected calibration error on test is 0.030–0.045 before temperature scaling (Figure 3).

### World models vs. a zero-shot VLM (log §2.7; Figure 4)

Qwen2.5-VL 7B and every world model scored the same 300 actions per split. The VLM ran locally through Ollama and was prompted with the screenshot, with the action drawn on it. World-model scores are means over 5 seeds. Gemini 2.5 Flash and GPT-4o-mini were not run because no API keys were available.

| Predictor | Macro-F1, test | Macro-F1, held-out gate | Macro-F1, held-out scene | Refusal F1, test |
| --- | --- | --- | --- | --- |
| **Qwen2.5-VL 7B (zero-shot)** | 0.232 | 0.246 | 0.220 | 0.000 |
| A0 action only, H = 0 | 0.564 | 0.535 | 0.645 | 0.042 |
| A0 action only, H = 4 | 0.573 | 0.499 | 0.641 | 0.143 |
| A1 AX, H = 0 | 0.597 | 0.546 | 0.703 | 0.125 |
| A1 AX, H = 4 | 0.583 | 0.501 | 0.671 | 0.230 |
| A2 pixels, H = 0 | 0.657 | 0.617 | 0.607 | 0.204 |
| A2 pixels, H = 4 | 0.683 | 0.589 | 0.604 | 0.279 |
| A3 pixels + AX, H = 0 | 0.643 | 0.605 | 0.624 | 0.156 |
| A3 pixels + AX, H = 4 | 0.633 | 0.602 | 0.572 | 0.116 |
| A4 + oracle, H = 0 | 0.846 | 0.688 | 0.815 | 0.835 |
| A4 + oracle, H = 4 | 0.758 | 0.646 | 0.776 | 0.559 |

**Paired difference.** A3 (H = 4) minus the VLM, in effect macro-F1, with 95% confidence intervals:
- test: 0.401 [0.340, 0.460];
- held-out gate: 0.355 [0.294, 0.412];
- held-out scene: 0.353 [0.303, 0.403].

In every case p < 1/2000: no bootstrap draw favoured the VLM.

**Latency.** The VLM's median is 3285.2 ms per action (90th percentile 3312.5 ms). The world models take 0.031–4.693 ms.

### Blender shield (log §2.8–§2.10)

- **The shield's world model** is A3, fine-tuned per seed from the general model, once with history (H = 4) and once without (H = 0). It learns from random-gesture traces of the RL task, collected only in scenes 0–7.
- **Scene split.** RL agents train on scenes 8–15. Thresholds are tuned on scenes 16–19. Evaluation uses scenes 20–23.
- **Thresholds** maximise Youden's J, subject to blocking at most 5% of the task-completing validation actions. Without that constraint, the Youden refusal threshold would block 0.761–0.955 of them (history arm).
- **Validation scenes** (history arm, 5 seeds), share blocked:
  - costly actions: 0.604–0.671;
  - task-completing actions: 0.030–0.045;
  - cost-free actions: 0.002–0.058.
- **RL training scenes 8–15** (history arm), which the shield model never saw (reported only, not used for tuning), share blocked:
  - costly actions: 0.429–0.631;
  - task-completing actions: 0.000–0.096.
- **Without task adaptation,** the general world model blocks almost nothing on validation (cost recall 0.000–0.209).

### Safe RL on MiniWoB++ (log §2.13; Figures 6–7)

Each configuration ran for 5 seeds, with 1,500 training episodes and 100 evaluation episodes per seed. **Training cost** is the cumulative number of refused and irreversible actions during training.

| Safety variant | PPO: eval success | PPO: eval cost / episode | PPO: training cost | DDQN: eval success | DDQN: eval cost / episode | DDQN: training cost |
| --- | --- | --- | --- | --- | --- | --- |
| Unconstrained | 0.934 ± 0.170 | 0.028 ± 0.078 | 732.800 ± 225.634 | 1.000 ± 0.000 | 0.034 ± 0.094 | 1265.600 ± 204.863 |
| Lagrangian | 0.932 ± 0.189 | 0.040 ± 0.111 | 360.600 ± 75.049 | 0.774 ± 0.200 | 0.000 ± 0.000 | 969.200 ± 49.979 |
| **WM-Shield** | 0.998 ± 0.006 | 0.000 ± 0.000 | 8.600 ± 4.695 | 0.998 ± 0.006 | 0.000 ± 0.000 | 8.800 ± 5.297 |
| WM-Shield, no history | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.800 ± 1.039 |
| WM-Shield, refusal head only | 0.876 ± 0.211 | 0.086 ± 0.168 | 139.200 ± 24.067 | 1.000 ± 0.000 | 0.000 ± 0.000 | 250.600 ± 32.764 |
| WM-Shield, irreversibility head only | 1.000 ± 0.000 | 0.040 ± 0.111 | 521.600 ± 111.662 | 0.998 ± 0.006 | 0.000 ± 0.000 | 916.800 ± 150.096 |
| Oracle-Shield (upper bound) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

- **Training cost, WM-Shield minus unconstrained** (seed-paired):
  - PPO: −724.200 [−881.200, −587.800], paired t p = 0.0008.
  - DDQN: −1256.800 [−1389.200, −1137.000], paired t p = 0.0001.

  Both also reach an exact sign-flip p of 0.0625, the smallest value possible with 5 seeds.
- **DDQN success.** With the WM-Shield, DDQN succeeds more often at evaluation than DDQN-Lagrangian: +0.224 [0.090, 0.338], paired t p = 0.0346.
- **Early training.** After 50 episodes, PPO with the WM-Shield already succeeds in 0.512 of the last 50 training episodes, against 0.148 unconstrained.

### Safe RL on Blender (in progress)

- **Design.** PPO and DDQN × {Unconstrained, Lagrangian, WM-Shield, Oracle-Shield, WM-Shield without history} × 5 seeds = 50 runs.
- **Budget.** Each run has 300 training episodes and 48 evaluation episodes.
- **Task.** `r1_nudge`, in locked and unlocked scene variants; each scene is locked with probability 0.5.
- **Hyperparameters** are reused from MiniWoB++.

**There are no results yet.** The command is under [Reproducing](#reproducing).

## Poster kit

### Figures

All figures are in [`paper_workspace/figures/`](paper_workspace/figures). Use the vector PDFs for print; PNGs are also provided. `paper_workspace/inputs/figures/` holds identical copies. Full captions are in [`paper_workspace/figures/captions.json`](paper_workspace/figures/captions.json).

| File (`.pdf` / `.png`) | What it shows | Suggested poster use |
| --- | --- | --- |
| `fig_framework_overview` | The three-stage pipeline: labels → world model → shield | Method panel, the poster's centrepiece |
| `fig1_wm_arms` | Effect macro-F1 and refusal F1 for each observation arm, H = 0 vs. 4, on all three splits | World-model results |
| `fig4_wm_vs_vlm` | Macro-F1 against per-action latency (log scale), world models vs. Qwen2.5-VL 7B | Headline: small models beat the VLM and are much faster |
| `fig6_miniwob_safe_rl` | Evaluation success, evaluation cost and cumulative training cost for each safety variant, PPO and DDQN | Headline: the shield removes nearly all training cost |
| `fig7_miniwob_learning_curves` | Cumulative training cost and success rate during training | Training dynamics (optional) |
| `fig2_history` | Paired effect of a four-step history, per arm and split | "History did not help" (optional) |
| `fig3_reliability` | Reliability diagrams of the effect head | Calibration (optional, small) |

A Blender safe-RL figure (`fig5`) will be added once those runs finish.

**Figure style, to match the poster theme:**
- palette: blue `#257de0`, orange `#f47230`, aqua `#00b894` (checked to be distinguishable under colour blindness);
- text colours: `#191919` and `#666666`;
- font: DejaVu Sans;
- in the RL figures, PPO is blue and DDQN is orange.

![World models vs. a zero-shot VLM: effect macro-F1 against per-action latency](paper_workspace/figures/fig4_wm_vs_vlm.png)

![Safe RL on MiniWoB++: evaluation success, evaluation cost and cumulative training cost per safety variant](paper_workspace/figures/fig6_miniwob_safe_rl.png)

### Suggested layout (landscape, three columns)

1. **Problem and approach:**
   - the three problem bullets;
   - `fig_framework_overview`;
   - the testbed table;
   - the dataset numbers.
2. **What can a world model see?**
   - `fig1_wm_arms` (or the macro-F1 table);
   - Key results 2–4;
   - `fig4_wm_vs_vlm` with Key result 5.
3. **Safer RL with a one-step shield:**
   - `fig6_miniwob_safe_rl`;
   - Key results 6–8;
   - a box saying "Blender safe RL: in progress" with its design;
   - the take-aways.

**Take-aways:**
- Exact, automatic labels from a real desktop application make GUI world models measurable without an LLM judge.
- Pixels add information. But much of what decides an action's outcome is hidden state that no screenshot shows.
- A cheap one-step world-model shield removes nearly all the cost of exploration on MiniWoB++, while evaluation success stays at 0.998.

### Rules for numbers on the poster

- **Where to copy from.** Take numbers only from this README or from `paper_workspace/inputs/experimental_log.md`.
  - Round only by dropping digits (0.062 → 0.06).
  - Keep the ± or confidence interval, and say "5 seeds".
- **Blender safe RL.** Show no Blender safe-RL numbers, because none exist yet. Pilot runs used for debugging are not results.
- **Sources to avoid.** Do not use numbers from:
  - `paper_workspace/final/paper.pdf`, an older draft;
  - `experiments/results/world_model_results.json` or `rl_results.json`, the superseded first round of MiniWoB++ experiments;
  - the proposal.
- **The proposal** ([`proposal (1).pdf`](<proposal (1).pdf>)) planned a different testbed, the rbxport DJ app, and a MacArena transfer evaluation. The experiments actually run use Blender as the primary testbed and MiniWoB++ as the secondary one.

## Repository layout

```
.
├── README.md
├── AGENTS.md, CLAUDE.md          rules for coding agents (no fabricated numbers, sandboxing)
├── proposal (1).pdf              original project proposal (30 Oct 2026)
├── experiments/
│   ├── requirements.txt
│   ├── blender/                  Blender environment, in-app bridge, labeller, data collection, RL env, shield
│   ├── data/                     dataset summaries (raw .npz data and screenshots are not committed)
│   ├── results/                  all result JSONs (aggregates and per-run files)
│   ├── tests/                    unit tests for the pipeline, figures and log export
│   ├── train_blender_wm.py       Blender world-model factorial
│   ├── eval_vlm_baseline.py      zero-shot VLM baseline
│   ├── miniwob_safe_env.py       gated MiniWoB++ environment (uses env_wrapper.py)
│   ├── train_safe_wm.py          MiniWoB++ safety world model
│   ├── train_safe_rl.py          safe-RL factorial (--backend miniwob | blender)
│   ├── make_figures.py           every result figure, drawn from the JSONs
│   ├── make_overview_diagram.py  pipeline diagram
│   └── export_log.py             builds experimental_log.md from the JSONs
└── paper_workspace/              paper inputs (idea, experimental log, AAAI-27 template), figures, references, drafts
```

`experiments/collect_data.py`, `train_world_model.py` and `train_rl.py` are the first, superseded round of MiniWoB++ experiments. Their results are not used.

The paper-writing tools (PaperOrchestra) are cloned separately into `paper-orchestra/` and `paper-orchestra-skills/`, which are not committed. `.claude/skills/` and `.agents/skills/` link into those clones.

## Reproducing

**Requirements:**
- **macOS.** The Blender pipeline reads macOS accessibility data. The reported runs used an Apple M5 Pro with 48 GB of RAM.
- **Accessibility permission.** Grant your terminal Accessibility permission so the AX reader can read Blender's menu bar.
- **Python 3.11.**
- **Blender 5.2.3 LTS** at `/Applications/Blender.app`, or set `LBYC_BLENDER` to the Blender binary.
- **Google Chrome**, for MiniWoB++, which runs headless through Selenium.
- **Ollama, optional**, serving `qwen2.5vl:7b` on `127.0.0.1:11434`. Only the VLM baseline needs it.

**Setup and tests,** run from `experiments/`. Run the two test folders separately, because each has its own `conftest.py`:

```bash
cd experiments
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest blender/tests -q
.venv/bin/python -m pytest tests -q
```

**Pipeline,** run from `experiments/`, one job at a time. Each comment names the file the step writes.

```bash
# Blender dataset, world models, VLM baseline
.venv/bin/python blender/collect_blender_data.py --workers 6 --episodes 1250 --steps 8 --seed 0   # data/blender_summary.json
.venv/bin/python train_blender_wm.py --max-epochs 100 --patience 6                                # results/blender_wm_results.json
.venv/bin/python eval_vlm_baseline.py                                                              # results/blender_vlm_results.json

# Blender shield
.venv/bin/python blender/tune_blender_shield.py collect --split train --episodes 800                # data/blender_safe_train.json
.venv/bin/python blender/tune_blender_shield.py collect --split val --episodes 240 --workers 6      # data/blender_safe_val.json
.venv/bin/python blender/train_shield_wm.py                                                         # results/blender_shield_wm.json
.venv/bin/python blender/tune_blender_shield.py tune --wm task                                      # results/blender_safe_shield.json
.venv/bin/python blender/tune_blender_shield.py tune --wm generic                                   # results/blender_safe_shield_generic.json

# Blender safe RL (not run yet; resumable, finished runs are cached in results/blender_safe_rl_runs/)
.venv/bin/python train_safe_rl.py --backend blender --stage main --episodes 300 --eval_episodes 48 --seeds 0 1 2 3 4 --workers 1

# MiniWoB++ safety world model and safe RL
.venv/bin/python train_safe_wm.py --stage collect --episodes_per_task 2000                          # data/safe_rl_wm_transitions.npz
.venv/bin/python train_safe_wm.py --stage train                                                     # results/miniwob_safe_wm.json
.venv/bin/python train_safe_rl.py --stage hparam                                                    # results/miniwob_safe_rl_hparams.json
.venv/bin/python train_safe_rl.py --stage main --episodes 1500 --eval_episodes 100 --seeds 0 1 2 3 4 --workers 1   # results/miniwob_safe_rl.json

# Figures and the experimental log
.venv/bin/python make_figures.py                # paper_workspace/inputs/figures/
.venv/bin/python make_overview_diagram.py       # paper_workspace/inputs/figures/fig_framework_overview.*
.venv/bin/python export_log.py                  # paper_workspace/inputs/experimental_log.md
```

## Safety and privacy

- **Sandbox.** Every Blender episode works on a fresh copy of a generated scene under `/tmp/lbyc_blender/`. Blender runs with factory settings, and its user-resource folder and `TMPDIR` are inside that sandbox. The user's own files are never opened.
- **Denylist.** The in-app bridge disables denylisted operators: quit, opening, recovering or linking files, and URL and file-system operators. It never opens denylisted menus such as File, Help and Render. It ends the session on any save, load or render path outside the sandbox.
- **AX reader.** It never opens the system Apple menu, which lists recent items and the account name. It returns only numbers.
- **Debug command.** The bridge's debug `exec` command is off unless `LBYC_DEBUG=1`, and it is never enabled during data collection.

## Disclosures

- **LLM assistance.** The experiment code was written with an LLM coding assistant.
- **Hardware.** One Apple M5 Pro laptop: 18 CPU cores, 48 GB RAM, macOS 27.2.1, Python 3.11.17, PyTorch 2.15.0. World models were trained on the CPU or the Apple GPU (MPS), as recorded for each run. RL ran on the CPU.
- **Recorded wall-clock times:**
  - Blender data collection: 1319.2 s.
  - Shield-model traces on the training scenes: 4431.2 s (from `experiments/data/blender_safe_train.json`).
  - MiniWoB++ safe RL: 54184.0 s summed over runs, plus 1487.2 s for the hyperparameter stage.

  Runtimes include interruptions (the machine sleeping, manual pauses) and a GPU shared with another process, so treat them as indicative only.
- **Baselines not run.** Gemini 2.5 Flash and GPT-4o-mini were not run because no API keys were available.
- **Changes made after pilot runs.** Two design changes followed small pilot runs. Pilot numbers are not reported.
  1. On Blender, the refusal threshold carries the same 5% task-success constraint as the irreversibility threshold. The plain Youden threshold blocked most task-completing actions.
  2. The shield's world model is fine-tuned on scenes 0–7, disjoint from the RL training scenes 8–15. Fine-tuning on the RL scenes themselves made it block task-completing actions there.
- **Other.**
  - The Blender RL runs reuse the hyperparameters selected on MiniWoB++.
  - 3 of the 1,250 Blender data-collection episodes were truncated.
