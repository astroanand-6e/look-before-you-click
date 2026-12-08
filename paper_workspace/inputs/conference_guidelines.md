# AAAI-27 Conference Guidelines

- **Target Venue:** AAAI-27 (Forty-First AAAI Conference on Artificial Intelligence), Main Technical Track.
- **Literature Cutoff:** 2026-12 (citation pool cutoff 2026-12-01). **Official AAAI-27 main-track deadline: full papers were due July 28, 2026, so it has passed (see the verified rules at the end).**
- **Page Limit:** 7 pages of technical content (excluding references and appendices/checklist). Additional pages are allowed for references only.
- **Layout:** Two-column letterpaper (`\documentclass[letterpaper]{article}`, `\usepackage[submission]{aaai2027}`). Double-blind anonymous submission.
- **Mandatory Sections:** Abstract, Introduction, Related Work, Problem Formulation, Method, Experiments, Discussion and Limitations, Conclusion, References.
- **Forbidden Packages:** `authblk`, `balance`, `CJK`, `float`, `flushend`, `fullpage`, `geometry`, `hyperref`, `navigator`, `indentfirst`, `layout`, `multicol`, `nameref`, `savetrees`, `setspace`, `stfloats`, `tabu`, `titlesec`, `tocbibind`, `ulem`, `wrapfig`, `times`, `helvet`, `courier`.
- **Forbidden Commands:** `\nocopyright`, `\addtolength`, `\balance`, `\baselinestretch`, `\clearpage`, `\columnsep`, `\newpage`, `\pagebreak`, `\pagestyle`, `\tiny`, negative `\vspace` or `\vskip`.
- **Citations:** `natbib` with `aaai2027.bst` (loaded automatically by `aaai2027.sty`). Use `\citet` and `\citep`.
- **Tables & Figures:** Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`); captions placed below tables and figures per AAAI style (no `\tiny` font).
- **Disclosure:** Per the project proposal, LLM-assisted code must be disclosed clearly in the paper.

## Verified AAAI-27 rules (official pages read on 2026-12-07)

Sources: aaai.org/conference/aaai/aaai-27/submission-instructions/ and
aaai.org/conference/aaai/aaai-27/supplementary-material/ (author kit:
aaai.org/authorkit27/).

- Timetable (main technical track, anywhere on earth): abstracts July 21, 2026;
  full papers July 28, 2026; supplementary material and code July 31, 2026;
  final notification November 30, 2026; camera-ready December 14, 2026;
  conference February 16-23, 2027, Montréal. This cycle is closed for new
  submissions.
- Length: the submission PDF has up to nine pages. Only references may go on
  pages 8 and 9. Any ethics statement counts inside the seven content pages.
  Acknowledgements are omitted for review.
- Reproducibility checklist: the one in the AAAI-27 Author Kit is completed and
  uploaded separately from the paper. Reviewers see it.
- Supplementary material: a Supplementary Document (PDF), a Media Archive
  (ZIP) and a Code and Data Package (ZIP) may be uploaded.
  - The paper must not point to supplementary material on the web, and that
    includes anonymous repositories.
  - Promises to release code after acceptance do not count as evidence of
    reproducibility.
  - All supplementary material must stay double-blind.
