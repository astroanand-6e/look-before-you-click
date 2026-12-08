# Inputs

The paper-orchestra pipeline expects the four files below in this
directory before you start. Optional figures go in `figures/`.

## Required

- `idea.md`                  — Idea Summary (Sparse or Dense; see io-contract.md)
- `experimental_log.md`      — Setup, raw numeric data, qualitative observations
- `template.tex`             — LaTeX template for the target conference
- `conference_guidelines.md` — Page limit, mandatory sections, formatting rules

## Optional

- `figures/`                 — Pre-existing figures (PNG/PDF). If empty, the
                               plotting agent generates everything from scratch.

See `skills/paper-orchestra/references/io-contract.md` in the repo for the
exact schemas of each file.

## AAAI-27 Author Kit files (checked 2026-12-07 against aaai.org/authorkit27/)

- `aaai2027.sty`, `aaai2027.bst`: byte-identical to the official kit.
- `ReproducibilityChecklist.tex`: the official checklist, unmodified (SHA-256
  `06a3459158089bf1c64b738986118f1d1566e816da4b710c6397561e33c3d5e6`).
  - Fill in a copy as `final/ReproducibilityChecklist.tex` at Step 6. Replace
    only the "Type your response here" lines.
  - AAAI asks for it to be uploaded separately from the paper.
