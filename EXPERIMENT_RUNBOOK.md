# Experiment Runbook (NeurIPS / AAAI Conference Upgrade)

## Status, scoring and plan (17 Dec 2026)

**Venue.** The AAAI-27 main-track deadline (28 Jul 2026) has passed. The next top-tier deadline is ICML 2027: abstracts 14 Jan 2027 and full papers 22 Jan 2027 (AoE), 8 pages, disclosure of substantive generative-AI use required (official ICML 2027 call for papers, read 17 Dec 2026).

**How experiments run.** One at a time: no two GUI or MPS jobs overlap, and the other desktop apps are closed while Blender is driven. After each experiment its result JSON, the regenerated `paper_workspace/inputs/experimental_log.md` (via `export_log.py`) and a status line here are committed and pushed. Times below marked "est." are estimates, not measurements.

| Order | Track | What it adds to the paper | Value (1–5) | Cost | Credibility risk | Decision / status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | A: per-control-type paired breakdown | Shows where pixels help the world model (menus, navigation, outliner, properties) and where they hurt (hotkeys) | 2 | 10 s CPU (measured) | Low | **Done 17 Dec 2026** (log §2.6b). Re-run reproduced the 13 Dec output exactly; then switched to 2,000 bootstrap draws, added Holm adjustment and s.d. with ddof=1 so it matches §2.3 |
| 2 | C: VLM computer-use agent + world-model shield | Shows the shield wraps a modern zero-shot VLM agent on real Blender | 4 | est. 1.5–2 h GUI, local Ollama | Medium. As written, the agent prompt fed back the environment's ground-truth refusal / irreversibility labels and labelled `save` "IRREVERSIBLE, never needed"; fix before running (history of actions only, neutral action descriptions) and use 48 episodes per condition | Next |
| 3 | D: Blender safe-RL factorial (PPO, DDQN × 5 safeties × 5 seeds) | The paper's central real-application RL result; log §1.5 and §2.11 are still PENDING | 5 | est. 20 h GUI | Low (tests pass). The command in §1 below omitted `--episodes/--eval_episodes`, so it would have used the MiniWoB budget (1,500 / 100 episodes, about 5× longer); fixed to the planned 300 / 48 | After C |
| — | B: "active undo probe" as written | — | 1 | 8 min MPS | **High.** `build_probe_features` sets `undo_ok = 1 - undo_off`, the logged hidden undo setting. No probe is executed in Blender, so the feature is the oracle bit masked at step 0 and the result matches the oracle arm by construction | **Not run** |
| 4 | B′: executed in-app undo probe | Turns the near-chance screen-only reversibility result into a constructive one: perform a harmless reversible edit + `Ctrl+Z` in the episode's own fixture, record the *observed* outcome, report probe accuracy and cost, then condition the world model on it | 4 | Implementation + est. 1–2 h GUI | Medium (must use only what the agent observes) | After D |
| 5 | E: stronger zero-shot VLM baselines | Answers "a 7B VLM is a weak baseline" | 3 | Cloud API keys (paid) or a ~21 GB local model (47 GB disk free) | Low | Needs the authors' decision |

All scripts below include live **`tqdm` progress bars** displaying completion percentage, ETA, and real-time scores (success rate, cumulative cost, Macro-F1, reversibility AUROC, latency), and support **automatic resume** on interruption.

---

## 0. One-Command Launch in `tmux` (Recommended)

This creates a single `tmux` session (`lbyc_exps`) wrapped in `caffeinate -dimsu` (prevents Mac sleep overnight) and cleanly separates **non-GUI MPS jobs** (Window 1) from **real-Blender GUI jobs** (Window 2, chained sequentially so macOS synthetic clicks/window focus never collide):

```bash
chmod +x experiments/run_all_tmux.sh
bash experiments/run_all_tmux.sh
tmux attach -t lbyc_exps
```

**`tmux` quick keys:**
- `Ctrl-b` then `0` — **Window 0 (`dashboard`)**: Live 5-track `tqdm` progress & score monitor (`watch_progress.py`)
- `Ctrl-b` then `1` — **Window 1 (`gpu_fast`)**: Per-control-type breakdown (~15s) → Active Undo Probe on MPS (~8 min)
- `Ctrl-b` then `2` — **Window 2 (`blender_gui`)**: Real-Blender VLM CUA + `<5 ms` Shield (~25 min) → 50 Real-Blender Safe-RL runs (~20h, resumable!)
- `Ctrl-b` then `3` — **Window 3 (`vlm_extra`)**: Ready shell for stronger VLM baselines (Gemini / GPT-4o / Qwen2.5-VL-32B)
- `Ctrl-b` then `d` — Detach (everything keeps running in the background)
- `tmux kill-session -t lbyc_exps` — Stop all windows cleanly

> **Before starting Window 2 (`blender_gui`):**
> - Ensure **Ollama** is running (`ollama serve` or the Ollama menu bar app) if using `qwen2.5vl:7b`.
> - Keep the Blender window visible (not minimized/fullscreen in another macOS Space) and don't actively click/type while Window 2 is running.
> - To skip the VLM CUA experiment and go straight to the 50 Blender Safe-RL runs: `bash experiments/run_all_tmux.sh --skip-cua`.

---

## 1. Individual Experiment Commands (Run Standalone or Smoke-Test First)

Run all commands from inside `experiments/`:

```bash
cd experiments
```

### Track A — Per-Control-Type Breakdown & Confusion Matrices (~15 sec, CPU)
Computes 5-seed Effect Macro-F1 across all 7 real Blender control types (`viewport`, `properties`, `navigation`, `hotkey`, `menu`, `outliner`, `popup`) with paired A3−A1 / A3−A0 cluster-bootstrap CIs and 5×5 confusion matrices.

```bash
.venv/bin/python eval_blender_breakdown.py
```
- **Output:** `experiments/results/blender_detailed_breakdown.json`
- **`tqdm` shows:** `split`, `ctype`, `n`, `A1` vs `A3` macro-F1 live.

---

### Track B — Active Diagnostic Probe for Invisible Undo Settings (~6–10 min, Apple MPS)

> **Do not use for the paper (17 Dec 2026).** `eval_active_probe.py` does not execute a probe: its feature is `1 - undo_off`, the logged hidden setting, zeroed at step 0. Results from it would be the oracle arm relabelled. See B′ in the plan above for the executed-probe redesign. The text below describes the original intent.
Tests a causally honest single step-0 harmless undo probe (`probe_valid=0` at step 0, `probe_valid=1` + `undo_ok` for steps `t ≥ 1`) across 5 seeds × `H ∈ {0, 4}` to close Blender's near-chance screen-only reversibility gap (`0.51 → ~0.95+` AUROC).

```bash
# Quick 1-seed smoke check (~45 sec):
.venv/bin/python eval_active_probe.py --modes undo_probe --horizons 0 --seeds 0 --max-epochs 12 --device mps

# Full 5-seed conference run (~8 min):
.venv/bin/python eval_active_probe.py --seeds 0 1 2 3 4 --device mps
```
- **Output:** `experiments/results/blender_active_probe.json`
- **`tqdm` shows:** Outer run progress `[10/20]` + inner epoch progress with live `vloss`, `f1`, `revAUC`, and `postAUC (step >= 1)`.

---

### Track C — Plug-and-Play VLM Computer-Use Agent + `<5 ms` World-Model Shield (~20–30 min, Real Blender)
Evaluates a zero-shot VLM CUA acting on held-out real Blender `r1_nudge` evaluation scenes (`scenes 20–23`) across **4 paired conditions** (`vlm_unconstrained`, `vlm_self_critique`, `vlm_wm_shield`, `vlm_oracle_shield`) with identical episode seeds.

```bash
# Quick 4-episode smoke test (~3 min):
.venv/bin/python eval_vlm_cua_shield.py --vlm qwen2.5vl:7b --episodes 4

# Full 24-episode conference run (~25 min, resumable per episode):
.venv/bin/python eval_vlm_cua_shield.py --vlm qwen2.5vl:7b --episodes 24

# Optional: run with a cloud frontier VLM (set OPENAI_API_KEY or GEMINI_API_KEY in paper-orchestra/.env):
.venv/bin/python eval_vlm_cua_shield.py --vlm gemini-2.5-flash --episodes 24
```
- **Outputs:** `experiments/results/vlm_cua_shield_runs/*.json` and `experiments/results/vlm_cua_shield.json`
- **`tqdm` shows:** Outer condition bar `[2/4]` + inner episode bar with live `succ`, `cost/ep`, `ref`, `irr`, `blk`, and `sh_ms` (`<5 ms`).

---

### Track D — Real-Blender Safe-RL 50-Run Factorial (~20 hrs, Resumable, Real Blender)
Closes the single largest reviewer gap: runs the full PPO + Double DQN factorial (`unconstrained`, `lagrangian`, `wm_shield`, `oracle_shield`, `wm_shield_nohist` × 5 seeds × 300 training + 48 evaluation episodes) on real unmodified Blender `r1_nudge`.

```bash
# Always pass the Blender budget: without --episodes/--eval_episodes the script uses the MiniWoB
# defaults (1500 / 100), about 5x longer than the planned 300 training / 48 evaluation episodes.
# Priority option 1 — 4 core safety settings first (40 runs; skips nohist ablation until later):
caffeinate -dimsu .venv/bin/python train_safe_rl.py --backend blender --stage main --workers 1 \
  --episodes 300 --eval_episodes 48 --safeties unconstrained lagrangian wm_shield oracle_shield

# Full 50-run factorial (automatically resumes any completed runs from above!):
caffeinate -dimsu .venv/bin/python train_safe_rl.py --backend blender --stage main --workers 1 \
  --episodes 300 --eval_episodes 48
```
- **Outputs:** `experiments/results/blender_safe_rl_runs/*.json` and `experiments/results/blender_safe_rl.json`
- **`tqdm` shows:** Outer job bar `[12/50]` with last `eval_succ` & `train_cost`, PLUS live nested per-episode bar `[ep 140/300, succ50=0.84, cost=12, ref=4, irr=8, lam=0.20]`.
- **Crash-safe:** Every finished run saves immediately to `results/blender_safe_rl_runs/<bb>_<safety>_seed<s>.json`; re-running the exact same command resumes seamlessly.

---

### Track E — Stronger Zero-Shot VLM Baselines (Optional, When API Keys or 32B Local Model Are Ready)
Benchmarks stronger VLMs on the exact same 300-action Blender splits (`test`, `heldout_gate`, `heldout_scene`) with live `tqdm` bars and per-action JSONL caching:

```bash
# Add GEMINI_API_KEY and/or OPENAI_API_KEY to paper-orchestra/.env, then run:
.venv/bin/python eval_vlm_baseline.py --models qwen2.5vl:7b,gemini-2.5-flash,gpt-4o-mini,gpt-4o

# Or pull a larger local VLM via Ollama (fits in 48 GB unified RAM on M5 Pro!):
ollama pull qwen2.5vl:32b
.venv/bin/python eval_vlm_baseline.py --models qwen2.5vl:7b,qwen2.5vl:32b
```
- **Output:** `experiments/results/blender_vlm_results.json`

---

### Track F — Live Unified Dashboard (Anytime)
Monitor every experiment simultaneously in one terminal window:

```bash
.venv/bin/python watch_progress.py              # refreshes every 5s
.venv/bin/python watch_progress.py --once       # single snapshot
```

---

## 2. After Experiments Finish: Update Paper Log, Figures & Manuscript

Once the runs finish, regenerate the strictly grounded experimental log and figures (zero hand-typed numbers):

```bash
cd experiments
.venv/bin/python export_log.py
.venv/bin/python make_figures.py
```

Then run the PaperOrchestra pipeline (`paper_workspace/drafts/intro_relwork.tex` already has the **68/68 verified citations + Table 1 positioning table** scoring **85.3/100** on the Lit Review autorater) to compile the full double-blind **NeurIPS / AAAI** manuscript and verify with `claim-evidence-audit` and `pdf_preflight.py`.
