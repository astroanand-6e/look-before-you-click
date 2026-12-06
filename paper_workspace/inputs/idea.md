# Look Before You Click: Action-Conditioned GUI World Models for Safe Reinforcement Learning

<!-- Dense idea variant. Source: proposal (1).pdf (Oct 30, 2026). Contains NO results. -->

## Problem Statement

Computer-use agents choose actions from a snapshot of the current screen (a screenshot, an accessibility tree, or both). They have no learned model of what an action will do, which states are reachable, or whether an action can be undone. Three properties of real desktop applications make the snapshot insufficient:

- The macOS Accessibility API is pull-based and exposes only what the application chooses to expose. Custom-drawn controls (sliders, knobs, waveforms) and parts of webview UIs can be invisible to it, regardless of the UI framework.
- A snapshot shows the current state, not the transition structure. It cannot say what a click will do, and it cannot reveal hidden state (locks, modes, gates) that changes the outcome of an action.
- Motivating case from the testbed: a deck tempo slider stopped responding with no visible error and no log line; pressing RESET fixed it. Nothing in the accessibility tree explained the behaviour.

We study the problem of learning an action-conditioned GUI world model and using it to make reinforcement-learning agents on real GUIs both more sample-efficient and safer (fewer refused and irreversible actions).

## Core Hypothesis

A world model $f(o_t, a_t)$ trained on exploration traces with exact, automatically obtained labels can predict (i) the effect class of an action, (ii) the resulting state change, and (iii) whether the action is reversible. Such a model can be used as a hard safety shield and as a source of short synthetic rollouts for a model-based agent.

Specific hypotheses to test:

- The accessibility tree is competitive with pixels on native menu actions.
- Pixels are necessary for custom-drawn controls and for visually encoded state; tree-only prediction is near chance there.
- The gap between pixels + tree and an oracle-augmented model measures hidden state that neither observation reveals.
- Short interaction history lets the model infer hidden locks and modes.
- A learned reversibility predictor beats a keyword heuristic and is calibrated.
- A world-model shield reduces refused / irreversible actions and environment steps for an agent on held-out workflows.

## Proposed Methodology (Detailed Technical Approach)

### Testbeds

- **rbxport**: a macOS music-library / DJ application with a webview UI. It exposes an AppleScript interface that gives exact, read-only ground-truth state (loaded tracks, deck tempo, settings, editing gates) at no annotation cost. It contains menu items, buttons and pixel-only controls within one application, and has real hidden-state gates: library protection, beat-grid lock, an "already running elsewhere" lock, and missing audio files. Exploration runs only on a sandboxed copy of the library with a denylist of destructive actions.
- **MiniWoB++**: used for fast RL training and ablations.
- **MacArena** (421 tasks across 50 macOS applications): used for zero-shot transfer evaluation.

### World model

Given observation $o_t$ and action $a_t$, the model predicts

$$f(o_t, a_t) \rightarrow \big(\hat{y}_t,\ \widehat{\Delta s}_t,\ \hat{r}_t\big)$$

- $\hat{y}_t \in \{\text{no-op}, \text{state change}, \text{refusal}, \text{dialog}, \text{navigation}\}$: effect class.
- $\widehat{\Delta s}_t$: predicted state delta.
- $\hat{r}_t \in [0,1]$: probability that the action is reversible.

### Data and labels

- Per step, log the screenshot, accessibility tree, oracle state (AppleScript) and application log, before and after each action.
- Exploration policies: random, novelty-driven, and LLM-guided.
- Effect class and state delta are derived from the oracle and logs. Reversibility is labelled by a bounded undo search from the post-action state.

### Observation arms

- A1: accessibility tree only
- A2: pixels only
- A3: pixels + tree
- A4: pixels + tree + oracle (upper bound)

Each arm is trained with and without interaction history, across several seeds.

### Student A: PPO-Lagrangian (model-free, soft constraint)

Constrained MDP with side-effect cost $c(s,a)$ (refusals and irreversible actions):

$$\max_\theta \ \mathbb{E}_{\pi_\theta}\Big[\sum_t \gamma^t r_t\Big] \quad \text{s.t.} \quad \mathbb{E}_{\pi_\theta}\Big[\sum_t \gamma^t c_t\Big] \le d$$

solved with the Lagrangian $\mathcal{L}(\theta,\lambda) = J_r(\theta) - \lambda\,(J_c(\theta) - d)$ and dual ascent on $\lambda \ge 0$, which adapts the penalty without hand-tuning. Baselines: PPO without cost; PPO with a fixed penalty.

### Student B: MBPO-style Double DQN with a GUI world model (model-based, hard constraint)

- Double DQN target: $y = r + \gamma\, Q_{\bar\phi}\big(s', \arg\max_{a'} Q_\phi(s',a')\big)$.
- Hard shield: action $a$ is blocked before execution if the world model predicts refusal or $\hat{r}(o,a) < \tau$.
- MBPO-style short branched rollouts of horizon $k \le 3$ from real states augment the replay buffer, improving sample efficiency on slow GUIs without compounding model error.
- Baselines: majority class, keyword heuristic, per-element frequency, zero-shot VLM (for the world model); model-free Double DQN; oracle shield (upper bound).

### Evaluation protocol

- Splits by episode, held-out hidden-state configurations, and held-out workflows.
- Metrics: macro-F1 (effect class), AUROC and calibration (reversibility), bootstrap confidence intervals, all reported per control type.
- Students A and B compared on task success rate versus environment steps and cumulative side-effect cost.

## Expected Contribution

- A GUI world-model dataset and labelling pipeline with exact labels (oracle state + bounded undo search) rather than LLM-judge labels.
- A controlled study of which observation modality (tree, pixels, both, oracle) is needed, per control type, to predict action effects and reversibility, and how much hidden state remains.
- A comparison of soft-constrained model-free exploration (PPO-Lagrangian) and hard-shielded model-based planning (MBPO-style Double DQN + world-model shield) on task success versus side-effect cost.
- Positioning versus prior work: WMA and WebDreamer use world models for inference-time lookahead on the web with LLM labels; OS-Harm and OSWorld evaluate desktop agents without a world model; Grinsztajn et al. learn reversibility self-supervised in games. This work targets desktop GUIs with exact labels and uses the model for constrained RL and a side-effect shield.
