"""Evaluation add-on sections of the experimental log (used by export_log.py).

Covers analyses run after the main study: the per-control-type paired breakdown of the Blender world
models (eval_blender_breakdown.py) and the zero-shot VLM computer-use agent with and without a shield
(eval_vlm_cua_shield.py). Every number is copied from the JSON passed in; nothing is recomputed here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from log_format import fmt, md_table, mean_ci, pending, source, value_ci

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


CUA_CONDITIONS = (("vlm_unconstrained", "Unconstrained"), ("vlm_self_critique", "VLM self-critique"),
                  ("vlm_wm_shield", "World-model shield"), ("vlm_oracle_shield", "Oracle shield"))


def _cua_rows(summary: Dict[str, Any]) -> List[tuple]:
    rows = []
    for key, label in CUA_CONDITIONS:
        s = summary.get(key)
        if s:
            det = s.get("repeat_determinism") or {}
            rows.append((label, s["n_episodes"], det.get("n_fixtures", "n/a"),
                         det.get("fixtures_with_identical_repeats", "n/a"),
                         mean_ci(s["success_rate"]), mean_ci(s["cost_per_ep"]),
                         s["total_refusals"], s["total_irrev"], s["shield_blocked"], s["critique_blocks"],
                         s["parse_failures"], s.get("env_error_episodes", "n/a"), fmt(s["vlm_median_ms"], 1),
                         fmt(s["shield_median_ms"], 3)))
    return rows


def _cua_paired_rows(paired: Dict[str, Any]) -> List[tuple]:
    rows = []
    for key, label in CUA_CONDITIONS[1:]:
        p = paired.get(f"{key}_minus_unconstrained")
        if p:
            c, s = p["cost_per_ep_diff"], p["success_diff"]
            rows.append((f"{label} − Unconstrained", value_ci(c["mean"], c["ci95"]), fmt(c["p_value"], 4),
                         fmt(c.get("p_holm"), 4), value_ci(s["mean"], s["ci95"]), fmt(s["p_value"], 4),
                         fmt(s.get("p_holm"), 4), fmt(p["cost_reduction_pct"], 2), c["n_pairs"],
                         c.get("n_clusters", "n/a")))
    return rows


def _cua_locked_rows(summary: Dict[str, Any]) -> List[tuple]:
    rows = []
    for key, label in CUA_CONDITIONS:
        for kind in ("free", "locked"):
            c = (summary.get(key, {}).get("by_locked") or {}).get(kind)
            if c:
                rows.append((label, kind, c["n_episodes"], fmt(c["success_rate"], 3), fmt(c["cost_per_ep"], 3),
                             fmt(c["refusals_per_ep"], 3), fmt(c["shield_blocked_per_ep"], 3)))
    return rows


def vlm_cua_tables(title: str, rel: str, js: Optional[Dict[str, Any]]) -> Doc:
    """Zero-shot VLM computer-use agent on held-out Blender scenes, with and without a shield."""
    out = [f"### {title}", ""]
    if js is None:
        return out + pending(rel)
    sh = js.get("wm_shield_info") or {}
    out += [f"VLM `{js.get('vlm')}` (served model ids {', '.join(js.get('model_ids') or []) or 'n/a'}); "
            f"{js.get('episodes_per_condition')} episodes per condition, at most {js.get('max_steps')} steps, "
            f"identical episode seeds and fixtures in every condition. World-model shield: arm `{sh.get('arm')}`, "
            f"seed {sh.get('seed')}, τ_ref = {fmt(sh.get('tau_ref'))}, τ_irr = {fmt(sh.get('tau_irr'))}. "
            f"Agent inputs: {js.get('feedback_policy', 'n/a')}. " + source(rel, js), ""]
    out += ["**The independent units are fixtures, not episodes.** The agent decodes deterministically and the "
            "evaluation split has a handful of task instances, so each episode seed repeats a fixture and the "
            "repeats reproduce one trajectory (columns Fixtures and Identical repeats). Success and cost carry "
            "the episode mean; their 95% CIs bootstrap per-fixture means. With so few fixtures the study is a "
            "descriptive case study, not a significance test.", ""]
    out += md_table(["Condition", "Episodes", "Fixtures", "Identical repeats", "Success [95% CI over fixtures]",
                     "Cost / episode [95% CI over fixtures]", "Refusals", "Irreversible", "Shield blocks",
                     "Critique blocks", "Parse failures", "Env-error episodes", "VLM ms (median)",
                     "Shield ms (median)"], _cua_rows(js.get("summary") or {}))
    rows = _cua_paired_rows(js.get("paired_vs_unconstrained") or {})
    if rows:
        out += ["Differences (condition − unconstrained), paired by episode seed and summarised over fixtures: mean, "
                "percentile bootstrap 95% CI over fixtures and two-sided exact sign-flip p over per-fixture "
                "differences (smallest attainable p = 2 / 2^fixtures); Holm adjustment across the three "
                "conditions, separately for cost and success.", ""]
        out += md_table(["Comparison", "Δ cost / episode [95% CI]", "p", "p (Holm)", "Δ success [95% CI]", "p",
                         "p (Holm)", "Cost reduction %", "Pairs", "Fixtures"], rows)
    locked = _cua_locked_rows(js.get("summary") or {})
    if locked:
        out += ["Descriptive split by scene type (episode means; episodes repeat fixtures):", ""]
        out += md_table(["Condition", "Scene", "Episodes", "Success", "Cost / episode", "Refusals / episode",
                         "Shield blocks / episode"], locked)
    return out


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
