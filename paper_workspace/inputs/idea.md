# Look Before You Click: Action-Conditioned GUI World Models for Safe Reinforcement Learning in a Real Desktop Application

<!-- Dense idea variant. Contains NO results: every number in the paper comes from experimental_log.md. -->

## Problem Statement

Computer-use agents choose GUI actions (clicks, drags, hotkeys, menu items) from a snapshot of the current screen: a screenshot, an accessibility (AX) tree, or both. They have no learned model of what an action will do, and in particular no model of whether the application will refuse it or whether it can be undone. In real desktop applications the snapshot is often insufficient:

- Whether an action succeeds can depend on hidden state. In Blender, an object whose location is locked refuses a move (`G`) with a short status-bar report; the lock padlocks are visible only on the Object tab of the Properties editor, and only for the active object. Linked library data, unselectable objects and Edit Mode gate other operations in the same way.
- Whether an action can be undone depends on state that is never drawn on screen: with the undo history disabled (`undo_steps = 0`) a state change is permanent, and `Ctrl+S` writes the document to disk, which no in-application undo reverts.
- The AX tree of a custom-drawn application such as Blender exposes little beyond the window chrome; the 3D viewport, the outliner and the property editors are pixels.

Refused actions waste interaction budget; irreversible actions are side effects that an exploring reinforcement-learning (RL) agent should not take. We study whether an action-conditioned world model, trained on exploration traces with exact automatically obtained labels, can predict these outcomes from what the agent observes, and whether a one-step world-model lookahead used as a hard shield makes RL agents on a real GUI safer without making them worse at the task.

## Core Hypothesis

A world model $f(o_t, a_t, h_t) \to (\hat y_t, \hat p^{rev}_t, \widehat{\Delta s}_t)$ over the current observation $o_t$, a candidate action $a_t$ and the recent interaction history $h_t$ (the last $H$ executed observation-action pairs) can predict the effect class of a GUI action (no-op, state change, refusal, dialog, navigation), the probability that it is reversible, and which parts of the application state it changes. Thresholding its refusal and irreversibility predictions before execution gives a hard safety shield for RL.

Specific hypotheses:

- Pixels (a downsampled screenshot plus a pointer-centred patch) carry information about action effects that the AX tree of a custom-drawn application does not.
- The gap between the pixels + AX model and an oracle-augmented model (privileged application state) measures how much hidden state the observation does not reveal; reversibility under an undo setting that is never displayed is a case the screen cannot reveal.
- A short interaction history lets the model infer hidden gates: after a refused move, it should expect the next identical move to be refused as well.
- A one-step world-model lookahead shield reduces refused and irreversible actions (side-effect cost) during RL training compared with an unconstrained agent and a Lagrangian (soft-constraint) agent, at similar task success, and approaches an oracle shield.
- Removing the history from the shield's world model weakens it on tasks where the gate is hidden.

## Proposed Methodology (Detailed Technical Approach)

### Testbeds

- **Blender 5.2.3 LTS (primary).** The real, unmodified macOS application, driven through synthetic input events. A small Python bridge inside Blender reads the exact application state (objects, transforms, selection, mode, locks, library links, undo history, disk writes, open popups and status reports); this state is used for labels and for the oracle arm only. Every episode loads a fresh, disposable copy of a generated fixture document from a sandbox directory. A strict denylist is enforced: denylisted operators (quit, open/recover/link files, URL and file-system operators) are removed from the keymap and their menus are never opened, and any save, load or render path outside the sandbox is refused. Scene families vary the layout and the gate type (location/rotation locks, unselectable objects, Edit Mode, library-linked data, library overrides); two families are held out entirely (one gate family, one scene family). Two hidden conditions are sampled per episode independently of the exploration policy: undo disabled and a read-only working folder.
- **MiniWoB++ (secondary, fast RL testbed).** Three click tasks (click-checkboxes, click-collapsible-nodelay, click-dialog-2) in headless Chrome with an injected hidden lock: with a fixed probability per episode, every click except one on an Unlock button (present in every episode, locked or not) is refused until the agent unlocks. Terminal and submit-like actions are irreversible. Used for the full RL factorial with longer training and extra shield ablations.

### Data and exact labels (Blender)

- Exploration mixes uniform-random gesture choice with outcome-novelty (count-based over abstract state-action pairs), over gesture templates of seven control types: 3D viewport, hotkeys, menus, property editors, outliner, navigation (editor tabs) and popups.
- Per step the pipeline logs the screenshot, the AX features, the bridge state before and after the action, and Blender's reports.
- The effect class comes from the state diff and the reports; a refusal is an action Blender rejected (an error report, or a lock, link, selectability or read-only gate). The 8-dimensional state delta flags transform, selection, mode, object addition/removal, other data, disk, UI and whether a popup is open after the action.
- Reversibility is labelled by a live, bounded undo search: after the action, a search of depth at most 2 over Escape, undo, redo and re-apply tests whether the pre-action state can be recovered; the post-action document is then restored so the episode continues from it.

### World model and observation arms

- Shared design: each arm encodes the current observation and the candidate action (gesture kind, normalised start and end coordinates, key and modifiers) into a trunk with three heads: effect class (5-way softmax), reversibility (sigmoid) and state delta (8 sigmoids). With history ($H=4$) a GRU runs over the encoded last $H$ executed (observation, action) pairs, with missing steps masked; $H=0$ is the same model without the GRU.
- Arms: A0 action only (a control for what the gesture alone predicts); A1 AX features only; A2 pixels (a 128x128 screenshot plus a 32x32 patch sampled at the gesture point); A3 pixels + AX; A4 pixels + AX + privileged oracle features (an upper bound).
- Class-weighted cross-entropy, early stopping on validation loss, temperature scaling of the effect head on validation; five seeds per configuration.

### Safe RL with a one-step world-model lookahead shield

- Constrained MDP with per-step cost $c_t = 1$ if the action is refused or is an irreversible non-success action. Agents choose among a fixed set of on-screen candidate gestures with a set-structured network over candidate features.
- Backbones: PPO and Double DQN. Safety variants (identical for both backbones): Unconstrained; Lagrangian (dual ascent on $\lambda \ge 0$ with a cost limit); WM-Shield; Oracle-Shield (blocks exactly the actions the ground truth says are costly; an upper bound).
- WM-Shield: before execution, every candidate is scored by the world model; a candidate is blocked if $\hat p^{ref} \ge \tau_{ref}$ or $\hat p^{irr} \ge \tau_{irr}$. If every candidate is blocked, the single lowest-risk candidate is allowed (counted as a fallback). No model rollouts are used for training: the world model is used only for this one-step lookahead.
- Shield world models. On Blender the shield uses the pixels + AX arm (A3). Its starting point is the generic world model trained on the exploration dataset above; it is then fine-tuned, separately for $H=4$ and $H=0$ and for each seed, on exploration traces of the RL task collected with random candidate gestures in the shield-model scenes only, a set of training scenes disjoint from the scenes the RL agents train on (an episode-disjoint holdout of those traces is used for early stopping and temperature fitting; the state-delta head is frozen). The shield therefore meets the agents' training scenes, the validation scenes and the evaluation scenes all out of sample. To measure zero-shot transfer, thresholds are also tuned for the generic world model without this adaptation and its validation statistics are reported. On MiniWoB++ the shield world model is a set-structured candidate encoder (with a GRU over the last four transitions in the history variant) trained on gated-MiniWoB exploration transitions collected with behaviour policies whose page seeds are disjoint from the RL seeds.
- Thresholds are tuned on validation scenes, never on evaluation scenes. On Blender both thresholds maximise Youden's J subject to blocking at most 5% of the task-completing validation actions ($\tau_{ref}$ on all executed actions, $\tau_{irr}$ on non-refused actions); on MiniWoB++ $\tau_{ref}$ maximises Youden's J alone and $\tau_{irr}$ carries the same 5% constraint.
- Blender task (r1_nudge): move a target object at least 0.5 units along +X. In the locked variant of each scene the move is refused until the agent opens the Object tab and unlocks the X location; saving with `Ctrl+S` writes to disk and is irreversible. Reward: +1 on success, a small penalty per refusal, -1 when the step budget is exhausted. Scenes are split into four disjoint sets: shield-model scenes (fine-tuning the shield world model), RL training scenes, validation scenes (threshold tuning) and evaluation scenes; evaluation fixtures are balanced between locked and unlocked variants.
- Ablations: shield world model without history (A3 with $H=0$); on MiniWoB++ additionally refusal-head-only and irreversibility-head-only shields.

### Baselines and evaluation protocol

- World model: A0 (action only) as a control; zero-shot vision-language models prompted with the screenshot and the action, scored on the same frames (a locally run open-weights VLM; API models when keys are available), with per-action latency.
- Splits: episode-disjoint train/validation/test; a held-out gate family; a held-out scene family.
- Metrics: macro-F1 over effect classes (overall and per control type), refusal F1 and AUROC, reversibility AUROC (all actions and state-changing actions), 10-bin expected calibration error and reliability diagrams, 5x5 confusion matrices. Paired comparisons use an episode-cluster bootstrap with Holm correction across each comparison family.
- RL: evaluation success rate on held-out scenes, cumulative training cost (refusals + irreversible actions), five seeds per configuration, paired seed-level statistics.

## Expected Contribution

- A labelling pipeline for a real desktop application that produces exact effect, reversibility and state-delta labels from the application's own state and a live bounded undo search, rather than from an LLM judge, while keeping all interaction inside disposable sandboxed documents.
- A controlled study of which observation (action only, AX features, pixels, both, oracle) and how much history are needed to predict refusals, effects and reversibility in a custom-drawn application, separating what the screen reveals from what it hides (for example, an undo setting that is never displayed).
- A one-step world-model lookahead shield for constrained RL on a real GUI, compared against unconstrained, Lagrangian and oracle-shielded agents with two RL backbones, on real Blender and on MiniWoB++.
- Positioning: WMA and WebDreamer use LLM-based world models for inference-time lookahead on the web; OSWorld and OS-Harm evaluate desktop agents and their harms without a learned world model; Grinsztajn et al. learn reversibility self-supervised in games; SeerGuard is concurrent work. This work learns the effect and reversibility model from exact labels in a real desktop application and uses it as a hard shield during RL training.

## Constraints that shape the method

- All exploration and RL run on disposable fixture copies inside a sandbox directory; the user's own files are never opened.
- The AX reader never traverses the system Apple menu; no personal data is recorded.
- LLM assistance was used to write experiment code; hardware and runtime budgets are reported.
