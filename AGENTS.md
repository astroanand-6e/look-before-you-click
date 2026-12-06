# Look Before You Click: agent instructions

Project: action-conditioned GUI world models for safe RL (proposal: `proposal (1).pdf`). Target venue: AAAI.

## Layout
- `paper-orchestra/`: Google's official PaperOrchestra Python pipeline (needs GEMINI/OPENAI keys in `paper-orchestra/.env`). Python env: `paper-orchestra/.venv`.
- `paper-orchestra-skills/`: community skill pack (Ar9av/PaperOrchestra). Agent-native, no API keys required. Symlinked into `.agents/skills/` (Antigravity, Codex, OpenCode) and `.claude/skills/` (Claude Code).
- `paper_workspace/`: PaperOrchestra workspace for this paper. `inputs/idea.md` is drafted from the proposal.
- `experiments/`: experiment code and raw results (create as needed).

## Rules
- Never fabricate numbers. `paper_workspace/inputs/experimental_log.md` may contain only results produced by code in `experiments/`, and each table must name the script and run/seed that produced it.
- rbxport exploration only on a sandboxed library copy with the destructive-action denylist enabled.
- Run Python helpers with `paper-orchestra/.venv/bin/python`.

## Writing the paper
Invoke the `paper-orchestra` skill (Claude Code: `/paper-orchestra`). It validates `paper_workspace/inputs/` first and stops if `experimental_log.md` is missing.
