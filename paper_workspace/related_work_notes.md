# Related Work positioning memo: Look Before You Click

All keys are in `refs.bib` and API-verified (`refs_verification.json`); cutoff 2026-12. Claims come from abstracts, plus full text where noted.

## 1. GUI agents and their benchmarks
**Cite:** `zheng2024seeact`, `deng2023mind2web`, `hong2024cogagent`, `cheng2024seeclick`, `wu2025osatlas`, `qin2025uitars`, `yang2023setofmark`, `agashe2025agents`. **Benchmarks:** `shi2017miniwob`, `liu2018workflow`, `zhou2024webarena`, `koh2024visualwebarena`, `drouin2024workarena`, `xie2024osworld`, `bonatti2025windowsagentarena`, `rawles2025androidworld`, `yang2025macosworld`, `kuntz2025osharm`.

These agents map a screenshot and/or DOM/accessibility tree to the next action; the benchmarks score end-task success with execution checkers, or harm with an LLM judge (OS-Harm).

**Prior work that comes close:**
- OSWorld's baselines already compare accessibility-tree, screenshot, screenshot+tree and Set-of-Mark inputs (full text checked).
- VisualWebArena targets visually grounded web tasks and identifies limitations of text-only agents.
- AndroidWorld's success checks inspect device system state programmatically, close in spirit to our read-only oracle.

So "tree vs. pixels" is not a new question for task success.

**How we differ:** we ask the modality question for predicting consequences (effect class, state delta, reversibility), per control type, with an oracle-augmented arm bounding the hidden state neither modality reveals. Labels are oracle-derived and per action, not end-of-task checks or LLM judgments. We evaluate none of these agents: no "outperforms" claims.

## 2. Blender and professional creative software
**Cite:** `gu2025blendergym`, `huang2024blenderalchemy`, `hu2024scenecraft`, `li2025screenspotpro`.

All three Blender agents work through Blender's Python layer: BlenderGym poses code-based reconstruction tasks, SceneCraft writes Python scripts, and BlenderAlchemy refines a Python program with a VLM judging the state (full text checked).

ScreenSpot-Pro includes Blender among its 23 professional applications but tests grounding only; the best model reaches 18.9%.

**How we differ:** we act through Blender's GUI, whose custom-drawn widgets the macOS Accessibility API largely cannot see, and predict each interaction's consequences, including native hidden-state gates (transform locks, unselectable objects, modes, linked library data). No verified paper models GUI-action consequences in Blender; write "prior Blender agents operate via scripting", not a universal "first".

## 3. World models: from RL to web and GUI agents
**Cite:** `oh2015action`, `ha2018world`, `hafner2025dreamerv3`, `janner2019mbpo`, `chae2025wma`, `gu2024webdreamer`, `ruan2024toolemu`, `yu2026seerguard`.

In RL, world models predict future frames or latents (Oh et al.; Ha & Schmidhuber; DreamerV3). MBPO limits compounding error with short branched model rollouts for policy training; we use no model rollouts at all: the world model only scores candidate actions one step ahead, as a shield.

**Prior work that comes close:**
- **WMA** trains an LLM to predict natural-language descriptions of an action's state differences for lookahead, explicitly to avoid irreversible mistakes.
- **WebDreamer** uses LLMs as world models and value functions to simulate candidate actions before committing, because the web is "rife with irreversible actions".
- **ToolEmu** emulates tool execution and judges risk, both with LMs.
- **SeerGuard** (ACM MM, Nov 2026; concurrent) is closest to our shield: a multi-task safety-augmented world model couples semantic next-state prediction with risk assessment to screen mobile GUI agents' actions before execution.

**How we differ:**
1. Our labels come from exact application state plus a live bounded-undo search; prior outcome targets are natural-language or semantic descriptions, LM emulations, or LM judgments.
2. We predict an explicit reversibility probability and evaluate its calibration (ECE).
3. Our compact discriminative model is used inside RL training, as a one-step lookahead hard shield (no model rollouts), not only as inference-time lookahead for an LLM agent.
4. Besides MiniWoB++, we study a custom-drawn desktop app (Blender on macOS); these works target the web, mobile apps or tool APIs.

Do not write "first GUI world model" or "first world-model safety filter for GUI agents".

## 4. Safe exploration, shielding, reversibility, side effects
**Cite:** `altman1999cmdp`, `achiam2017cpo`, `ray2019safetygym`, `stooke2020pid`, `garcia2015survey`, `alshiekh2018shielding`, `goodall2023approximate`, `huang2024safedreamer`, `eysenbach2018leave`, `grinsztajn2021reversibility`, `krakovna2019penalizing`, `turner2020conservative`.

CMDP methods bound expected cost: CPO with near-constraint-satisfaction guarantees per update, PPO-Lagrangian (Safety Gym) with a learned multiplier whose oscillations cause violations during training (Stooke et al.). Shields block unsafe actions before execution, originally from temporal-logic specifications.

**Prior work that comes close:**
- **AMBS** already shields RL agents with a learned world model, needing no prior knowledge of safety dynamics (Atari).
- **SafeDreamer** adds Lagrangian constraints to Dreamer's world-model planning.
- **Leave No Trace** aborts when a learned reset value predicts irreversibility.
- **Grinsztajn et al.** learn reversibility self-supervised.
- **Relative reachability** and **AUP** penalize side effects as lost state reachability or lost ability to optimize auxiliary rewards.

**How we differ:**
- Our reversibility signal is supervised by real undo outcomes in a production GUI and calibrated.
- Hidden-state refusals form a cost class separate from irreversibility.
- We compare a hard learned one-step shield against a soft Lagrangian constraint and an oracle shield under one CMDP cost, with the same two RL backbones (PPO and Double DQN) for every variant.

State the limitation plainly: our shield inherits model error and, unlike Alshiekh et al., has no formal guarantee.

## 5. Methods and evaluation we use (no novelty claimed)
- RL algorithms: `schulman2017ppo`, `mnih2015dqn`, `vanhasselt2016ddqn` (`janner2019mbpo` is related work only: we train no policy on model rollouts).
- Calibration: `guo2017calibration`, `naeini2015obtaining` (ECE).
- Statistical reporting: `efron1993bootstrap`, `agarwal2021precipice`, `henderson2018matters` (multi-seed results with bootstrap CIs).

## Novelty checklist for the writer
**Not new; do not claim:** a GUI world model; a tree-vs-pixel comparison; a world-model shield; learned reversibility; world models for safe RL.

**Defensible:**
- exact oracle plus bounded-undo labels
- a calibrated reversibility head
- a per-control-type modality ablation for consequence prediction, with an oracle upper bound, on a custom-drawn desktop app
- a hard-shield vs. Lagrangian comparison under one CMDP on real GUIs

**Evaluation rule:** we run none of WMA, WebDreamer, SeerGuard, AMBS or SafeDreamer; call them related or concurrent work, never beaten baselines.

**Swap-in candidates** (verified; omitted for the 50-entry cap): ViMo (ICLR 2026), MobileDreamer (Findings of EMNLP 2026), MacArena (arXiv 2026, 421 macOS tasks), UFO (NAACL 2025).
