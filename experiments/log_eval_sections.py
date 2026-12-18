"""Evaluation add-on sections of the experimental log (used by export_log.py).

Covers analyses run after the main study: the per-control-type paired breakdown of the Blender world
models (eval_blender_breakdown.py). Every number is copied from the JSON passed in; nothing is
recomputed here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from log_format import fmt, md_table, pending, source, value_ci

Doc = List[str]
BREAKDOWN_COMPARISONS = (("A3_minus_A1_H0", "A1_ax_tree_H0"), ("A3_minus_A0_H0", "A0_action_H0"))
BREAKDOWN_REF = "A3_pixels_ax_H0"


def _arm_f1(cell: Dict[str, Any], key: str) -> str:
    arm = cell.get("arms", {}).get(key)
    if not arm:
        return "n/a"
    return f"{fmt(arm['macro_f1_mean'])} ± {fmt(arm['macro_f1_std'])}"


def _breakdown_rows(cells: Dict[str, Any]) -> List[tuple]:
    rows = []
    for ctype, cell in cells.items():
        row: List[Any] = [ctype, cell.get("n"), _arm_f1(cell, BREAKDOWN_REF)]
        for comp, base in BREAKDOWN_COMPARISONS:
            t = cell.get("paired", {}).get(comp)
            row += [_arm_f1(cell, base)]
            row += ([value_ci(t["diff"], t.get("ci95")), fmt(t.get("p_value"), 4), fmt(t.get("p_holm"), 4)]
                    if t else ["n/a", "n/a", "n/a"])
        t0 = next((cell["paired"][c] for c, _ in BREAKDOWN_COMPARISONS if c in cell.get("paired", {})), None)
        row += [t0.get("n_boot") if t0 else "n/a", t0.get("n_clusters") if t0 else "n/a"]
        rows.append(tuple(row))
    return rows


def breakdown_tables(title: str, rel: str, js: Optional[Dict[str, Any]]) -> Doc:
    """Per-control-type macro-F1 of pixels+AX (A3) against AX-only (A1) and action-only (A0), H=0."""
    out = [f"### {title}", ""]
    if js is None:
        return out + pending(rel)
    cfg = js.get("config") or {}
    out += ["Effect macro-F1 per control type at H=0 (mean ± s.d. over seeds) and the paired difference "
            "A3 − A1 / A3 − A0 of the seed-mean macro-F1 on identical transitions: 95% CI and two-sided p from a "
            "paired bootstrap over episodes (clusters); Holm adjustment within each (split, comparison) family "
            "across control types. p = 0 means no bootstrap draw fell on the other side of zero (p < 1/Draws). "
            + source(rel, js, seeds=cfg.get("seeds")), ""]
    hdr = ["Control type", "n", "A3 pixels+AX", "A1 AX-only", "A3 − A1 [95% CI]", "p", "p (Holm)",
           "A0 action-only", "A3 − A0 [95% CI]", "p", "p (Holm)", "Draws", "Episodes"]
    for split, cells in (js.get("per_control_type") or {}).items():
        out += [f"Split `{split}`:", ""] + md_table(hdr, _breakdown_rows(cells))
    return out
