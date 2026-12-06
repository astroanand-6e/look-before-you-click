# AAAI-27 Conference Guidelines

- **Target Venue:** AAAI-27 (Forty-First AAAI Conference on Artificial Intelligence), Main Technical Track.
- **Submission Deadline / Literature Cutoff:** 2026-12.
- **Page Limit:** 7 pages of technical content (excluding references and appendices/checklist). Additional pages are allowed for references only.
- **Layout:** Two-column letterpaper (`\documentclass[letterpaper]{article}`, `\usepackage[submission]{aaai2027}`). Double-blind anonymous submission.
- **Mandatory Sections:** Abstract, Introduction, Related Work, Problem Formulation, Method, Experiments, Discussion and Limitations, Conclusion, References.
- **Forbidden Packages:** `authblk`, `balance`, `CJK`, `float`, `flushend`, `fullpage`, `geometry`, `hyperref`, `navigator`, `indentfirst`, `layout`, `multicol`, `nameref`, `savetrees`, `setspace`, `stfloats`, `tabu`, `titlesec`, `tocbibind`, `ulem`, `wrapfig`, `times`, `helvet`, `courier`.
- **Forbidden Commands:** `\nocopyright`, `\addtolength`, `\balance`, `\baselinestretch`, `\clearpage`, `\columnsep`, `\newpage`, `\pagebreak`, `\pagestyle`, `\tiny`, negative `\vspace` or `\vskip`.
- **Citations:** `natbib` with `aaai2027.bst` (loaded automatically by `aaai2027.sty`). Use `\citet` and `\citep`.
- **Tables & Figures:** Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`); captions placed below tables and figures per AAAI style (no `\tiny` font).
- **Disclosure:** Per the project proposal, LLM-assisted code must be disclosed clearly in the paper.
