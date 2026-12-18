#!/usr/bin/env bash
# Launch all NeurIPS / AAAI experiments in an organized tmux session with live tqdm pbars.
#
# Usage:
#   bash experiments/run_all_tmux.sh                # full conference suite (default)
#   bash experiments/run_all_tmux.sh --skip-cua     # skip VLM CUA shield, jump straight to 50 Blender RL runs
#   bash experiments/run_all_tmux.sh --vlm gpt-4o-mini --cua-episodes 48
#
# Note on macOS GUI contention:
#   Real-Blender GUI jobs (VLM CUA Shield -> Blender Safe RL) are chained sequentially in Window 2
#   so synthetic clicks/focus never collide. Non-GUI MPS/CPU jobs run immediately in Window 1.

set -euo pipefail

SESSION="lbyc_exps"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments"
PY="$EXP_DIR/.venv/bin/python"

VLM_MODEL="qwen2.5vl:7b"
CUA_EPISODES="48"
SKIP_CUA="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vlm) VLM_MODEL="$2"; shift 2 ;;
    --cua-episodes) CUA_EPISODES="$2"; shift 2 ;;
    --skip-cua) SKIP_CUA="1"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists! Attach with:"
  echo "  tmux attach -t $SESSION"
  exit 0
fi

mkdir -p "$EXP_DIR/results/logs"

# Window 0: Unified multi-bar tqdm dashboard
tmux new-session -d -s "$SESSION" -n "dashboard" -c "$EXP_DIR"
tmux send-keys -t "$SESSION:dashboard" \
  "$PY watch_progress.py --blender-rl-total 50 --vlm-cua-total $((CUA_EPISODES * 4))" C-m

# Window 1: Fast non-GUI MPS/CPU experiments (Per-Control-Type Breakdown + Active Undo Probe)
tmux new-window -t "$SESSION" -n "gpu_fast" -c "$EXP_DIR"
tmux send-keys -t "$SESSION:gpu_fast" \
  "caffeinate -dimsu bash -lc '$PY eval_blender_breakdown.py; echo \"=== Window 1 (gpu_fast) DONE ===\"'" C-m
# eval_active_probe.py is deliberately not run: its probe feature is the logged hidden undo setting
# (oracle information), not an executed probe. See EXPERIMENT_RUNBOOK.md, plan item B'.

# Window 2: Real-Blender GUI experiments (chained sequentially so macOS window focus never collides)
tmux new-window -t "$SESSION" -n "blender_gui" -c "$EXP_DIR"
if [[ "$SKIP_CUA" == "1" ]]; then
  GUI_CMD="$PY train_safe_rl.py --backend blender --stage main --workers 1 --episodes 300 --eval_episodes 48 && $PY export_log.py && $PY make_figures.py"
else
  GUI_CMD="$PY eval_vlm_cua_shield.py --vlm $VLM_MODEL --episodes $CUA_EPISODES && $PY train_safe_rl.py --backend blender --stage main --workers 1 --episodes 300 --eval_episodes 48 && $PY export_log.py && $PY make_figures.py"
fi
tmux send-keys -t "$SESSION:blender_gui" \
  "caffeinate -dimsu bash -lc 'export NO_PROXY=127.0.0.1,localhost; $GUI_CMD; echo \"=== Window 2 (blender_gui) DONE ===\"'" C-m

# Window 3: Optional stronger VLM baselines shell (ready to launch once keys / Ollama 32B model exist)
tmux new-window -t "$SESSION" -n "vlm_extra" -c "$EXP_DIR"
tmux send-keys -t "$SESSION:vlm_extra" \
  "echo 'Ready for stronger VLM baselines. Examples:'; echo '  .venv/bin/python eval_vlm_baseline.py --models qwen2.5vl:7b,gemini-2.5-flash,gpt-4o-mini,gpt-4o'; echo '  .venv/bin/python eval_vlm_baseline.py --models qwen2.5vl:32b'" C-m

tmux select-window -t "$SESSION:dashboard"

echo ""
echo "✅ Started tmux session '$SESSION' with 4 windows:"
echo "   0: dashboard    — live multi-bar tqdm scoreboard"
echo "   1: gpu_fast     — per-control-type breakdown (~15s) + active undo probe (MPS, ~8m)"
echo "   2: blender_gui  — VLM CUA + world-model shield -> 50 Real-Blender Safe-RL runs (est. 20 h, resumable)"
echo "   3: vlm_extra    — shell ready for Gemini / GPT-4o / Qwen2.5-VL-32B baselines"
echo ""
echo "Attach now with:"
echo "  tmux attach -t $SESSION"
echo "Switch windows: Ctrl-b then 0/1/2/3 | Detach (keep running): Ctrl-b then d"
