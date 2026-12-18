# Research Brief: Look Before You Click

Living context for the PaperOrchestra pipeline (template:
`paper-orchestra-skills/skills/shared/research_brief_template.md`). Every number
quoted in the paper must be copied from `inputs/experimental_log.md`; this brief
points to log sections instead of restating numbers.

## §1 · Core Claim and Narrative
_Written by: outline-agent, Step 1 (2026-12-07)_

**Core claim:** In a sandboxed real desktop application (Blender 5.2.3 LTS), an
action-conditioned world model trained on exact labels from the application's own
state predicts the effect class of a GUI action better from pixels plus AX
features than from the action alone (log §2.6: test and held-out gate family,
not the held-out scene family), but the outcomes that matter for safety are
largely hidden: refusal F1 and the reversibility AUROC of state-changing actions
stay far below the oracle-augmented model for every observation arm, and a short
interaction history never improves any metric significantly (log §2.2, §2.6).
Used as a one-step lookahead hard shield inside PPO and Double DQN on gated
MiniWoB++, a learned world model removes most of the side-effect cost of RL
training without lowering evaluation success, at the price of always unlocking
first (log §2.13); the real-Blender RL result is pending (log §2.11).

_Correction (2026-12-07, before Step 3 drafting): an earlier version of this
claim said pixels + AX predict refusals far better than the action alone. The log
does not support that: on the test split refusal F1 is 0.202 (A3, H0) vs 0.175
(A0, H0), a difference that is not significant after Holm correction, and refusal
AUROC is 0.835 vs 0.894. Pixels help refusal F1 only on the held-out gate family
(A3 − A0 = +0.149, Holm-significant) and hurt it on the held-out scene family
(−0.209)._

**Narrative tension:** Computer-use agents commit to clicks, drags and hotkeys
without predicting consequences. In custom-drawn professional applications, the
conditions that decide refusals and irreversibility (transform locks shown on one
Properties tab, linked data, Edit Mode, an undo history that is disabled but never
displayed, disk writes) are hidden from both pixels and the accessibility tree.
Existing GUI world models use language-model targets for inference-time lookahead
of web or mobile agents; they are not trained on exact application-state labels
and are not used to constrain RL exploration.

**Key novelty framing:** Do not claim the first GUI world model or the first
Blender agent (see `related_work_notes.md`, novelty checklist). The contribution is
the combination, scoped to the evaluated testbeds: (i) exact effect, reversibility
and state-delta labels from a real desktop application via the state diff plus a
live bounded undo search on disposable sandboxed documents; (ii) a controlled
observation-by-history study that separates what the screen reveals from what it
hides (oracle-augmented arm as an upper bound); (iii) a learned one-step lookahead
hard shield compared with unconstrained, Lagrangian and oracle-shielded agents
under one CMDP cost with the same two RL backbones. SeerGuard is concurrent work;
WMA, WebDreamer, ToolEmu, SafeDreamer and AMBS are related work only (none is run).

**Outline decisions:**
- Plotting plan: 8 figures. `fig_framework_overview` is a diagram built from
  idea.md only; the 7 plots are driven by experimental_log.md. `fig1_wm_arms`,
  `fig2_history`, `fig3_reliability` and `fig6_miniwob_safe_rl` are already
  rendered by `experiments/make_figures.py` into `inputs/figures/`;
  `fig4_wm_vs_vlm` (log §2.7) and `fig5_blender_safe_rl` (log §2.11) wait for
  results; `fig7_miniwob_learning_curves` needs a new `make_figures.py` function
  that reads the result JSON curves (never re-typed numbers).
- Related Work clusters: 2.1 GUI Agents and Their Benchmarks; 2.2 World Models
  for Agents; 2.3 Safe RL, Shielding and Reversibility.
- Section structure:
  - Abstract
  - 1. Introduction
  - 2. Related Work (2.1 to 2.3)
  - 3. Problem Formulation (3.1 Action-Effect Prediction; 3.2 Constrained MDP
    with Refusal and Irreversibility Costs)
  - 4. Method (4.1 Sandboxed Real-Blender Testbed and Exact Labels; 4.2 World
    Model and Observation Arms; 4.3 One-Step Lookahead Shield for PPO and Double
    DQN)
  - 5. Experiments (5.1 Setup; 5.2 Which Observations Predict Action Effects?;
    5.3 What the Screen Does Not Show; 5.4 Calibration, Latency and Zero-Shot
    VLMs; 5.5 Safe RL on Real Blender; 5.6 Safe RL on MiniWoB++ and Shield
    Ablations)
  - 6. Discussion and Limitations
  - 7. Conclusion
- The single "content" subsection of Abstract, Introduction, Discussion and
  Conclusion follows the `example-output.json` convention ("Abstract Content")
  and must not be rendered as a `\subsection`; the validator's orphan warnings
  for these four sections are expected.
- Technical appendix (separate file, AAAI-27): reliability diagrams if they do
  not fit, MiniWoB++ learning curves, per-control-type tables, full paired
  comparison tables, hyper-parameter selection and the disclosure details.

**Potential weaknesses identified at outline stage:**
- The history hypothesis in idea.md is not supported: H = 4 never improves a
  metric significantly after Holm correction and lowers macro-F1 in several cells
  (log §2.6). Report it as a negative result; do not soften it into "mixed".
- Reversibility AUROC on state-changing actions is near chance for every
  observation arm and high only with oracle features (log §2.2, §2.6). The
  Blender shield's irreversibility test therefore rests on a weak signal; the
  generic shield model's irreversibility AUROC on validation scenes is low
  (log §2.10). Discuss before claiming anything about irreversibility blocking on
  Blender.
- On MiniWoB++ the no-history shield is as safe as the history shield (log
  §2.13). The DOM `focused`/`tampered` flags in the state features (log §1.6) are
  a plausible explanation; present it as a hedge, not a finding.
- The MiniWoB++ WM-Shield is more conservative than the oracle shield
  (unlock-first rate, candidate-level false blocks; log §2.13); discuss it with
  the measured counts.
- The DDQN Lagrangian dual-learning-rate selection was infeasible on the
  development seeds and fell back to a default (log §1.6); disclose it.
- Blender RL reuses the hyper-parameters selected on MiniWoB++; disclose it.
- The zero-shot VLM comparison covers only the locally available model(s); API
  models were unavailable (empty keys). State this, report only models with
  status ok, and never present the VLM comparison as exhaustive.
- Scope: one application on one OS, eight fixture families, one RL task
  (r1_nudge); three gated MiniWoB++ tasks; one laptop. Every claim in the
  abstract and introduction must stay inside this scope.
- Disclosures required (idea.md Constraints, log §1.1): LLM-assisted experiment
  code; hardware and wall-clock budgets including sleep interruptions and the
  user-requested pause; 6-worker data collection before the switch to sequential
  runs; 3 truncated episodes and 1 bridge error in the dataset; generic versus
  task-adapted shield world model; GPU shared with a local VLM server; a stale VLM
  cache discarded before the final VLM run; the two pilot-driven changes to the
  Blender shield protocol (threshold rule and scene split, next two bullets).
- Blender shield thresholds (log §2.9; must be disclosed as a design change made
  after a pilot): tau_ref was first chosen by Youden J alone, the MiniWoB++
  criterion. On the validation scenes that threshold blocked most task-completing
  G-moves (log §2.9, column "Youden-only success-block"), and in a 30-episode
  pilot no shielded agent completed the task (pilot not saved as JSON: cite only
  the validation table, never pilot numbers). tau_ref now carries the same
  constraint tau_irr always had: at most 5% of task-completing validation
  gestures blocked. Thresholds are still tuned on the validation scenes only;
  the RL evaluation scenes are untouched. The mechanism is a hidden lock: before
  the agent opens the Object tab, a refused and a successful move look the same.
  Broad (not task-adapted) models cannot meet the constraint at all (log §2.10),
  which is why the RL shield uses the task-adapted models.
- Blender scene split (must be disclosed as a second design change made after a
  pilot): the task-adapted shield world model was first fine-tuned on exploration
  of all sixteen training scenes, the same scenes the RL agents train on. On those
  scenes it blocked task-completing moves far more often than on the validation
  scenes: a scene's locked and free copies look the same while the padlocks are
  hidden, and the random exploration retries refused moves, so the model learned
  each training scene's share of refusals. A 150-episode PPO pilot with that shield
  hardly ever completed the task. The training scenes are now split: the shield
  world model is fine-tuned on scenes 0-7 and the agents train on scenes 8-15;
  thresholds stay on validation scenes 16-19 and evaluation on scenes 20-23, so
  the shield meets every scene the agents see out of sample. Log §2.9 reports the
  deployed shield's block rates on scenes 8-15 (report only, never used to select
  a threshold). Pilot and diagnostic numbers were not saved as JSON: never cite them.
- VLM comparison (log §1.4, §2.7): the bootstrap p-values print as 0.0000
  because no draw out of 2000 favoured the VLM; write p < 1/2000 (or "no
  bootstrap draw"), never p = 0. The reference world model of the paired test
  (A3, H = 4) is not the best world model on the VLM subset; do not call it the
  best.

**Pending inputs (Steps 4 to 6 wait for them):** log §1.5 and §2.11 (Blender
safe RL). The VLM baseline (§1.4, §2.7), the task-adapted shield world model
(§2.8) and its thresholds (§2.9, §2.10) are in the log.

## §2 · Literature Landscape
_Written by: literature-review-agent, Step 3 (2026-12-07)_

**What the literature says about the core claim:** GUI world models already
exist. Web and mobile agents use them to simulate candidate actions before
execution (chae2025wma, gu2024webdreamer, luo2026vimo, cao2026mobiledreamer,
kang2026precogui, yu2026latent). The concurrent SeerGuard screens mobile actions
for risk with one (yu2026seerguard), and a decoder-free action-conditioned
verifier exists (zhang2026rightscreen). The novelty is therefore not "a GUI world
model". It is three things:
1. exact per-action effect, reversibility and state-delta labels taken from a
   production application's own state and a live undo search;
2. a controlled observation and history study with an oracle bound that
   measures what the screen hides;
3. a learned one-step hard shield inside RL training, compared with Lagrangian
   and oracle agents under one cost.

zhao2026predictive finds the predictions behind world-model guardrails
unreliable, which motivates evaluating prediction quality directly.

**Strongest prior work (must address in the paper):**
- yu2026seerguard: concurrent. It predicts the semantic next state plus action
  risk to guard mobile agents at inference time, with targets derived from
  screens or a language model. We did not run it: describe it as concurrent and
  never claim to beat it.
- zhang2026rightscreen: a decoder-free action-conditioned verifier in
  representation space. Because of it, never claim the first discriminative or
  decoder-free GUI world model.
- chae2025wma, gu2024webdreamer: web world models used for lookahead at
  inference time. luo2026vimo, cao2026mobiledreamer, kang2026precogui and
  yu2026latent predict the next mobile screen (as images, sketches, layouts or
  latents).
- pillai2026desktopdelta: offline recognition of transitions that have already
  been executed, not prediction before execution.
- goodall2023approximate (AMBS): the closest learned-model shield in RL (Atari).
  shperberg2022learning (ShieldPPO): a database of previously catastrophic
  state-action pairs. huang2024safedreamer: Lagrangian constraints in
  world-model planning.
- yan2025mcpworld: a hybrid API/GUI testbed whose tasks include Blender, and
  li2025screenspotpro has professional software in grounding. Never say Blender
  is absent from GUI testbeds: say that dedicated Blender agents act through
  Python (gu2025blendergym, huang2024blenderalchemy, hu2024scenecraft).
- jones2026benign, kuntz2025osharm (harms from computer-use agents) and
  bang2026lost (recovery after side effects; API rollback limited to the web)
  motivate the problem in the Introduction.

**Gaps confirmed by the literature:**
- No surveyed work labels the refusal or reversibility of individual GUI actions
  with exact application-state ground truth before execution. Existing GUI world
  models take targets from next screens or language models.
- No surveyed work measures how much of refusal and reversibility the screen
  hides, using an oracle-augmented bound.
- No surveyed safe-RL work supervises reversibility with a production
  application's undo outcomes, or treats refusals as a cost of their own. No
  surveyed work compares a learned shield with Lagrangian and oracle agents on
  GUIs.

**Baseline comparisons — verification status:** every system run in our
experiments is our own implementation (log §1.3 to §1.6). The cited systems
below are context only.
| Baseline | In citation_pool? | Confidence tier |
|---|---|---|
| PPO (schulman2017ppo) | yes | high |
| Double DQN (vanhasselt2016ddqn) | yes | high |
| Lagrangian CMDP agents (altman1999cmdp; stooke2020pid) | yes | medium / high (see note) |
| Zero-shot VLM, qwen2.5vl:7b (bai2025qwen25vl) | no (method ref) | verified on arXiv |
| SeerGuard, WMA, WebDreamer, other GUI world models | yes | high (not run) |

Notes on the two non-high entries:
- altman1999cmdp is medium because the 1999 book's DOI resolves to the 2021 CRC
  reprint. Keep year 1999.
- ray2019safetygym is low because it is not indexed in Crossref or OpenAlex: it
  is an OpenAI technical report. Its title and abstract were checked against the
  primary PDF (cdn.openai.com/safexp-short.pdf).

**Related Work cluster coverage:**
| Cluster | Papers found | Notes |
|---|---|---|
| 2.1 GUI Agents and Their Benchmarks | 24 | MCPWorld includes Blender tasks; OSWorld already compares tree, screenshot and combined inputs for task success |
| 2.2 World Models for Agents | 16 | the 2026 GUI world models and SeerGuard (concurrent) |
| 2.3 Safe RL, Shielding and Reversibility | 13 | ShieldPPO added on 2026-12-07 |
| Introduction only | 4 | schulman2017ppo, vanhasselt2016ddqn, jones2026benign, bang2026lost |

pillai2026desktopdelta (2.1 and 2.2) and zhao2026predictive (2.2 and 2.3) are
each counted under both of their clusters. Coverage is 55 of 55 pool papers
(threshold 49), checked by `citation_coverage.py`.

**Anything the section-writing agent should know:**
- `drafts/intro_relwork.tex` is final for Step 4: preserve it verbatim except
  for the `% TODO(step 4)` comment in the Introduction's results paragraph.
  Replace that comment with the real-Blender safe-RL headline, copied from log
  §2.11.
- Method references outside the pool must be cited in §§3 to 5:
  - cho2014gru (GRU history encoder); loshchilov2019adamw; paszke2019pytorch;
  - zaheer2017deepsets (MiniWoB++ candidate encoder); huang2022masking
    (invalid-action masking);
  - guo2017calibration and naeini2015obtaining (temperature scaling, ECE);
  - efron1993bootstrap; holm1979simple; youden1950index;
  - agarwal2021precipice and henderson2018matters (RL evaluation practice);
  - mnih2015dqn; bai2025qwen25vl (VLM baseline); blender2026 (testbed, §4.1).
- `aaai2027.bst` prints `eprint` but not `doi` or `url`. Every arXiv-only entry
  carries an `eprint` field.
- Allowed novelty wording: "to our knowledge, the first to label per-action GUI
  effects and reversibility from a production application's own state and a
  live undo search". Not allowed: "first GUI world model" or "first
  discriminative GUI world model".
- blender.org answers automated requests with HTTP 403. The version cited in
  blender2026 was confirmed from the installed application bundle (5.2.3 LTS,
  2026-10-22).

### §2 addendum (2026-12-17): targeted gap-closing review
_Written by: literature-review-agent, supplementary pass. Cutoff 2026-12-17._

**Method.** Generic web queries (no project or personal detail), then each
candidate checked against the arXiv API (title, authors, date, abstract). The
Semantic Scholar public endpoint returned HTTP 429, so it was not used and no key
was requested. Venue and year came from OpenAlex; then `cross_verify.py`
(Crossref plus OpenAlex) ran on the 17 additions: 17 high, 0 medium, 0 low,
0 conflict, 0 retracted. The pool is now 85 papers (min cite 76); the draft cites
all 85. Jansen et al. (CONCUR 2020) is not on arXiv: authors, abstract and venue
come from OpenAlex.

**New strongest prior work (must address):**
- thananjeyan2021recovery, bharadhwaj2021conservative, srinivasan2020learning:
  learned safety critics and a recovery policy. A reviewer will ask why we do not
  run one. A Recovery-RL-style critic trained online from the agent's own
  violations is the natural baseline; it is not run yet.
- kwon2025adaptive: shield with hidden-parameter inference from transition
  history plus conformal bounds. The closest treatment of hidden state in
  shielding. Our 4-step history did not help (0 of 45 Holm-corrected
  comparisons improved), so never claim history resolves hidden state.
- jansen2020safe, yang2023safe: probabilistic and logic shields. Context.
- angelopoulos2024conformal, angelopoulos2025learn, strawn2023conformal,
  vahs2026safetycritical, ren2023robots: conformal and risk-control calibration.
  Conformal shielding is established. Never present conformal thresholds as new.
  Our thresholds (Youden J with a success-block cap on validation) carry no
  guarantee.
- yang2026taskstate (TaskVM, 14 Oct 2026): per-action reversible, compensatable,
  irreversible taxonomy for GUI agents. The closest reversibility framing; it has
  no learned predictor and no RL. Never claim a first reversibility taxonomy.
- fokou2026parallax: rollback through checkpointed pre-destructive state in an
  agent security architecture (single author, preprint).
- chen2025shieldagent, lee2025verisafe: rule and formal-specification guardrails
  for web and mobile agents. Context for what "shield" means in the agent
  literature.
- xu2026how: mobile world models help more as prior perception or training
  supervision than as post-hoc verifiers. A counterpoint to our framing; state
  that we evaluate a pre-execution filter inside RL training and do not test
  post-hoc self-reflection.
- udupa2026informationdriven: budgeted active perception for predictive safety
  monitoring (HMM and DFA setting).

**Scoop check (late 2026).** No work found that trains an action-conditioned world
model on exact application-state labels and uses it as a one-step shield inside
RL on a real desktop application. The search is limited to generic web queries
and arXiv; absence of evidence is not proof. Re-run before submission.

**What the paper may not claim:** first conformal shield; first reversibility
taxonomy for GUI agents; first hidden-state shielding; any comparison with
Recovery RL, CSC, Adaptive Shielding or TaskVM (none was run).

**What the literature implies for the experiments:**
- A learned online safety critic (Recovery-RL style) baseline separates "exact
  offline labels" from "learned from own violations".
- A soft-penalty baseline and a threshold sweep (Lagrangian alone is a thin
  baseline).
- If calibration is claimed at all: Learn then Test for two simultaneous risks
  (missed hazard and success-block rate), with the exchangeability caveat across
  held-out scenes.
- Probing the hidden undo bit by acting is not evaluated; the oracle arm only
  bounds its value.

| Cluster (addendum) | Papers added | Keys |
|---|---|---|
| Learned safety critics, recovery | 3 | srinivasan2020learning, bharadhwaj2021conservative, thananjeyan2021recovery |
| Probabilistic and learned shields | 3 | jansen2020safe, yang2023safe, kwon2025adaptive |
| Conformal and risk control | 5 | angelopoulos2024conformal, angelopoulos2025learn, strawn2023conformal, vahs2026safetycritical, ren2023robots |
| GUI-agent reversibility and guardrails | 5 | yang2026taskstate, fokou2026parallax, chen2025shieldagent, lee2025verisafe, xu2026how |
| Information gathering | 1 | udupa2026informationdriven |

## §3 · Figure Insights
_Written by: plotting-agent, Step 2 (2026-12-07)_

Every data figure is drawn by `experiments/make_figures.py` from the result JSON
files only. The overview diagram is drawn by `experiments/make_overview_diagram.py`
from fixed text taken from `idea.md`, with no result values. Both scripts write
to `inputs/figures/`, and the files were then copied unchanged into `figures/`
(PlotOn mode). After any regeneration, copy them again and re-run `figure_lint.py`.
No data was cleaned, interpolated or re-typed.

**Figures produced:**
| figure_id | type | key insight the figure communicates |
|---|---|---|
| fig_framework_overview | diagram | Three stages: exact labels from sandboxed real Blender, an action-conditioned world model with five observation arms and an optional GRU, and a one-step lookahead hard shield inside PPO / Double DQN training |
| fig1_wm_arms | plot | Pixels raise effect macro-F1 over action-only and AX on the test split and the held-out gate family, but not on the held-out scene family. Refusal F1 stays low for A0 to A3 and is far higher with oracle features (A4): refusals are largely hidden (log §2.2, §2.6) |
| fig2_history | plot | A four-step history never helps significantly: every filled (Holm-significant) marker lies at or left of zero (log §2.6) |
| fig3_reliability | plot | The uncalibrated effect head lies close to the diagonal for every arm; the low-confidence bins hold few predictions and are erratic (log §2.5) |
| fig6_miniwob_safe_rl | plot | WM-Shield and Oracle-Shield reach near-ceiling evaluation success at near-zero training cost with both backbones. The refusal-only and irreversibility-only ablations each keep part of the cost (log §2.13) |
| fig7_miniwob_learning_curves | plot | Shielded agents accumulate almost no cost from the first episodes and also reach high training success earlier than the unconstrained and Lagrangian agents (log §2.13 learning-curve tables) |
| fig4_wm_vs_vlm | plot | PENDING (log §2.7). Draw it and caption it once the VLM result file exists |
| fig5_blender_safe_rl | plot | PENDING (log §2.11). Draw it and caption it once the Blender RL result file exists |

**Surprising patterns in the data:**
- The shield also speeds up learning on MiniWoB++. At the first curve
  checkpoint, both shielded variants have a much higher training success than
  the unconstrained and Lagrangian agents, with both backbones (log §2.13,
  success learning-curve table). Report it with the table values and no causal
  claim beyond "removing refused and irreversible candidates shrinks the action
  space".
- The Double DQN Lagrangian agent plateaus below every other variant in
  training success and in evaluation success. Its dual learning rate fell back
  to a default (log §1.6), so present this together with that disclosure.
- On the held-out scene family the pixel advantage disappears and A1 (AX) is
  the best non-oracle arm on macro-F1 and refusal F1 (log §2.2). This is a
  generalisation limit to state, not to hide.
- The largest significant history losses are for the oracle arm A4
  (fig2_history, log §2.6). Report the counts and do not speculate about the
  mechanism.
- The t-based 95% intervals over five seeds pass a success rate of 1 in
  fig6_miniwob_safe_rl and fig7_miniwob_learning_curves. The captions say so;
  the intervals are not clipped.

**Section writing implications:**
- fig_framework_overview: §4 Method (first figure, top of page 2). It mirrors
  §4.1 to §4.3.
- fig1_wm_arms: §5.2, the main observation-arm result.
- fig2_history: §5.3. Keep it in the main text if the page budget allows,
  otherwise move it to the technical appendix and quote the gain and loss
  counts from log §2.6.
- fig3_reliability: technical appendix. Quote the ECE values from the log §2.5
  table in the main text.
- fig6_miniwob_safe_rl: §5.6. fig7_miniwob_learning_curves: technical appendix,
  or §5.6 if space remains.
- fig5_blender_safe_rl (§5.5) and fig4_wm_vs_vlm (§5.4) are not rendered yet.
  Under the 7-page limit the main text holds at most four or five figures:
  overview, fig1, fig5, fig6, plus fig2 if it fits.
- Figures label A1 "AX tree" and A3 "pix+AX". In the text call A1 "AX
  (accessibility-tree) features" so that the two read as the same arm.

**Page budget (measured 2026-12-07, trial build of `drafts/intro_relwork.tex`):**
the Introduction and Related Work fill pages 1 and 2 and run onto the top of
page 3, about 2.2 of the 7 content pages. Sections 3 to 7, with fig1, fig5,
fig6 and the overview figure, must fit in about 4.8 pages. If Step 6's preflight
reports more than 7 pages, Step 5 should first tighten Related Work: shorten
the lists of agents and benchmarks in §2.1 and merge the two world-model
sentences in §2.2. Every pool citation stays, so the 90% coverage still holds.
The build compiled with 0 LaTeX errors, 0 BibTeX warnings and 0 undefined
citations. It needed `\affiliations{...}`, which `aaai2027.sty` requires and
`inputs/template.tex` lacked; both files now have it.

**Reference-length risk (official AAAI-27 rule; see `inputs/conference_guidelines.md`):**
the submission PDF may have at most nine pages, and only references may go on
pages 8 and 9. In the trial build the 55 pool references alone take about 2.25
pages. With the roughly 15 method references the list will reach about 2.8
pages, so seven full content pages would push the PDF to page 10.

At Step 6, measure the total page count. If it exceeds nine:
1. In `refs.bib`, shorten author lists longer than about ten names to
   "and others". Candidates include bai2025qwen25vl and paszke2019pytorch.
   Full metadata stays in `refs_verification.json`.
2. Shorten venue strings.
3. End the content before the bottom of page 7.

Never drop a cited claim to save space without re-running the coverage gate.
