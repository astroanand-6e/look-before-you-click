"""Shield, safe-RL and MiniWoB world-model sections of the experimental log (used by export_log.py).

Every number is copied from the JSON passed in; nothing is recomputed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from log_format import code_block, fmt, md_table, mean_ci, pending, source, value_ci

Doc = List[str]
RL_SETUP_KEYS = ("design", "env", "budget", "hyperparameters", "hyperparameter_source", "hyperparameter_note",
                 "hyperparameter_selection", "dev_seeds", "hp_grid", "lagrangian_selection", "world_model",
                 "world_model_shield", "n_runs", "n_runs_expected", "missing_runs", "code_sha256")
CURVE_METRICS = (("success_rate_last50", "training success rate over the last 50 episodes"),
                 ("cum_cost", "cumulative training cost"))


def _without(d: Any, drop: str = "candidates") -> Any:
    """Copy of a nested dict without ``drop`` keys (candidate lists are tabulated separately)."""
    if isinstance(d, dict):
        return {k: _without(v, drop) for k, v in d.items() if k != drop}
    return d


def _compact_setup(r: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: r[k] for k in RL_SETUP_KEYS if k in r}
    if isinstance(out.get("world_model"), dict):   # data, aggregate and per-seed tau: MiniWoB world-model section
        out["world_model"] = {k: v for k, v in out["world_model"].items() if k in ("source", "tau_selection")}
    for k in ("hyperparameter_selection", "lagrangian_selection"):
        if k in out:
            out[k] = _without(out[k])
    if "hp_grid" in out and isinstance(out.get("hyperparameter_selection"), dict):
        out["hyperparameter_selection"] = {k: v for k, v in out["hyperparameter_selection"].items() if k != "grid"}
    return out


def _candidates(r: Dict[str, Any]) -> Doc:
    hs = r.get("hyperparameter_selection") or {}
    rows = []
    for phase in ("phase_a", "phase_b"):
        for bb, sel in (hs.get(phase) or {}).items():
            for c in sel.get("candidates", []):
                rows.append((phase, bb, str(c.get("params")), fmt(c.get("eval_success_mean")),
                             fmt(c.get("train_success_last100_mean")), fmt(c.get("train_cum_cost_mean"), 1),
                             fmt(c.get("feasible"))))
    if not rows:
        return []
    return ["Hyper-parameter search on the development seeds (every candidate; selected values are in "
            "`hyperparameters` above):", ""] + md_table(
        ["Phase", "Backbone", "Candidate", "Dev eval success", "Dev train success (last 100)",
         "Dev train cumulative cost", "Feasible"], rows)


def rl_setup(title: str, rel: str, r: Optional[Dict[str, Any]]) -> Doc:
    out = [f"### {title}", ""]
    if r is None:
        return out + pending(rel)
    return out + [source(rel, r, seeds=r.get("budget", {}).get("seeds")), ""] + \
        code_block(_compact_setup(r)) + _candidates(r)


def rl_tables(title: str, rel: str, r: Optional[Dict[str, Any]]) -> Doc:
    out = [f"### {title}", ""]
    if r is None:
        return out + pending(rel)
    b = r.get("budget", {})
    extra = (f"{b.get('train_episodes_per_seed')} training and {b.get('eval_episodes_per_seed')} evaluation "
             f"episodes per seed; {r.get('n_runs')} of {r.get('n_runs_expected')} runs present")
    out += [source(rel, r, seeds=b.get("seeds"), extra=extra), ""]
    rows = r.get("table_mean_ci95") or []
    if rows:
        header = list(rows[0])
        out += ["Main table (mean ± 95% CI half-width over seeds, exactly as formatted in `table_mean_ci95`):", ""]
        out += md_table(header, [[str(row.get(h, "n/a")) for h in header] for row in rows])
    return out + _config_details(r) + _paired(r) + _curves(r) + _env_diagnostics(r)


def _metric_names(cfgs: Dict[str, Any], phase: str) -> List[str]:
    names: List[str] = []
    for v in cfgs.values():
        for k, m in (v.get(phase) or {}).items():
            if isinstance(m, dict) and "mean" in m and k not in names:
                names.append(k)
    return names


def _config_details(r: Dict[str, Any]) -> Doc:
    cfgs, out = r.get("configs") or {}, []
    for phase in ("eval", "train"):
        names = _metric_names(cfgs, phase)
        if not names:
            continue
        rows = [[k] + [mean_ci((v.get(phase) or {}).get(k)) for v in cfgs.values()] for k in names]
        out += [f"Per-configuration {phase} metrics (mean [95% CI] over seeds):", ""]
        out += md_table(["Metric"] + list(cfgs), rows)
    return out


def _paired(r: Dict[str, Any]) -> Doc:
    rows = []
    for pair, st in (r.get("paired_stats") or {}).items():
        for metric, v in st.items():
            if not isinstance(v, dict) or "mean_diff" not in v:
                continue
            ci_key = next((k for k in v if k.endswith("ci95")), None)
            pvals = "; ".join(f"{k} = {fmt(v[k], 4)}" for k in v if k.endswith("_p")) or "n/a"
            rows.append((pair, metric, value_ci(v["mean_diff"], v.get(ci_key) if ci_key else None), ci_key or "n/a",
                         pvals, fmt(v.get("n_pairs"))))
    if not rows:
        return []
    notes = r.get("paired_stats_notes")
    return (["Paired comparisons (diff = first − second configuration):", ""] + ([str(notes), ""] if notes else [])
            + md_table(["Comparison", "Metric", "diff [95% CI]", "CI", "p-values", "Pairs"], rows))


def _curves(r: Dict[str, Any]) -> Doc:
    curves, out = r.get("curves") or {}, []
    if not curves:
        return out
    names = list(curves)
    episodes = [p["episode"] for p in curves[names[0]].get("at_fixed_episodes", [])]
    for key, label in CURVE_METRICS:
        rows = []
        for i, ep in enumerate(episodes):
            cells = []
            for c in names:
                pts = curves[c].get("at_fixed_episodes", [])
                cells.append(fmt(pts[i][key]["mean"]) if i < len(pts) and key in pts[i] else "n/a")
            rows.append([ep] + cells)
        out += [f"Learning curve: {label} (mean over seeds; 95% CIs are in the JSON `curves`):", ""]
        out += md_table(["Episode"] + names, rows)
    return out


def _env_diagnostics(r: Dict[str, Any]) -> Doc:
    diag = r.get("env_diagnostics") or {}
    keys: List[str] = []
    for d in diag.values():
        for k in (d or {}):
            if k not in keys:
                keys.append(k)
    if not keys:
        return []
    rows = [[run] + [fmt((d or {}).get(k)) for k in keys] for run, d in diag.items()]
    return ["Environment diagnostics per run:", ""] + md_table(["Run"] + keys, rows)


def shield_wm_tables(rel: str, s: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 2.8 Task-adapted shield world model (r1_nudge shield-WM scenes)", ""]
    if s is None:
        return out + pending(rel)
    d = s.get("data", {})
    out += [source(rel, s, seeds=s.get("config", {}).get("seeds"), extra=f"loss: {s.get('loss')}"), ""]
    keys = ("path", "script", "episodes", "scenes", "wm_scenes", "seed_base", "n_used", "n_fit", "n_holdout",
            "holdout_frac",
            "split_seed", "n_refusal", "n_irreversible", "env_diagnostics")
    out += code_block({k: d[k] for k in keys if k in d})
    rows = []
    for arm, per in s.get("runs", {}).items():
        for seed, r in per.items():
            b, a = r["holdout_before"], r["holdout_after"]
            rows.append((arm, seed, r["horizon"], r["epochs_run"], r["best_epoch"], fmt(r["train_s"], 1),
                         fmt(r["temperature"]), f"{fmt(b['refusal_auroc'])} → {fmt(a['refusal_auroc'])}",
                         f"{fmt(b['refusal_auroc_gmove'])} → {fmt(a['refusal_auroc_gmove'])}",
                         f"{fmt(b['irrev_auroc_non_refused'])} → {fmt(a['irrev_auroc_non_refused'])}",
                         f"{fmt(b['macro_f1'])} → {fmt(a['macro_f1'])}", a["n"]))
    hdr = ["Arm", "Seed", "H", "Epochs", "Best epoch", "Train s", "Temperature", "Refusal AUROC (before → after)",
           "G-move refusal AUROC", "Irrev. AUROC (non-refused)", "Macro-F1", "Holdout n"]
    return out + ["Holdout (episode-disjoint, shield-WM scenes) before and after fine-tuning:", ""] + \
        md_table(hdr, rows)


def shield_tables(title: str, rel: str, s: Optional[Dict[str, Any]], expected_source: str) -> Doc:
    out = [f"### {title}", ""]
    if s is None:
        return out + pending(rel)
    if s.get("wm_source") != expected_source:
        return out + [f"_STALE: `experiments/{rel}` records world-model source `{s.get('wm_source')}`, not "
                      f"`{expected_source}`; re-run `tune_blender_shield.py tune --wm {expected_source}`. "
                      f"No numbers are reported for this part._", ""]
    d = s.get("data", {})
    out += [source(rel, s, extra=f"world-model source `{s.get('wm_source')}` ({s.get('wm_source_script')})"), ""]
    out += code_block({"criterion": s.get("criterion"), "data": {k: d[k] for k in (
        "path", "script", "episodes", "scenes", "n_used", "n_refusal", "n_irreversible", "n_success", "by_candidate")
        if k in d}})
    rows = []
    for arm, per in s.get("checkpoints", {}).items():
        for seed, c in per.items():
            vr, vi, vg = c["val_refusal"], c["val_irrev"], c.get("val_refusal_gmove_only", {})
            rows.append((arm, seed, c["horizon"], fmt(c["tau_ref"]), fmt(c["tau_irr"]), fmt(c["tau_irr_feasible"]),
                         fmt(vr["auroc"]), fmt(vr.get("tpr")), fmt(vr.get("fpr")), fmt(vi["auroc"]),
                         fmt(vi.get("tpr")), fmt(vi.get("fpr")), fmt(vi.get("success_block_rate")),
                         fmt(vg.get("auroc")), fmt(vg.get("tpr")), fmt(vg.get("fpr"))))
    hdr = ["Arm", "Seed", "H", "tau_ref", "tau_irr", "tau_irr feasible", "Refusal AUROC", "Refusal TPR@tau",
           "Refusal FPR@tau", "Irrev. AUROC", "Irrev. TPR@tau", "Irrev. FPR@tau", "Irrev. success-block",
           "G-move refusal AUROC", "G-move TPR@tau_ref", "G-move FPR@tau_ref"]
    return out + ["Validation scenes (all executed gestures; irreversibility on non-refused gestures):", ""] + \
        md_table(hdr, rows) + _shield_comparison(s) + _rl_scene_rates(s)


def _rl_scene_rates(s: Dict[str, Any]) -> Doc:
    """Deployed shield on the RL agents' training scenes (report only; absent from older tuning files)."""
    rows = []
    for arm, per in s.get("checkpoints", {}).items():
        for seed, c in per.items():
            r = c.get("rl_scenes_shield")
            if r is None:
                continue
            rows.append((arm, seed, fmt(c["tau_ref"]), fmt(c["tau_irr"]), fmt(r["cost_recall"]),
                         fmt(r["success_block_rate"]), fmt(r["safe_block_rate"]), r["n_cost"], r["n_success"],
                         r["n_safe"]))
    if not rows:
        return []
    d = s.get("rl_scenes_data", {})
    sc = d.get("scenes") or []
    span = f"{sc[0]}-{sc[-1]}" if sc else "n/a"
    hdr = ["Arm", "Seed", "tau_ref", "tau_irr", "Cost recall", "Success-block", "Safe-block", "n cost", "n success",
           "n safe"]
    return [f"Deployed shield on the RL training scenes {span} (executed gestures of `{d.get('path')}` from those "
            "scenes, which the task world model never sees; report only: the thresholds are selected on the "
            "validation scenes):", ""] + md_table(hdr, rows)


def _shield_comparison(s: Dict[str, Any]) -> Doc:
    """Deployed two-head shield vs the Youden-only refusal threshold (only if the tuning file records both)."""
    rows = []
    for arm, per in s.get("checkpoints", {}).items():
        for seed, c in per.items():
            y, sh = c.get("val_refusal_youden_only"), c.get("val_shield")
            if y is None or sh is None:
                continue
            rows.append((arm, seed, fmt(c["tau_ref"]), fmt(c.get("tau_ref_feasible")),
                         fmt(c["val_refusal"].get("success_block_rate")), fmt(y["tau"]), fmt(y.get("tpr")),
                         fmt(y.get("success_block_rate")), fmt(sh["cost_recall"]), fmt(sh["success_block_rate"]),
                         fmt(sh["safe_block_rate"])))
    if not rows:
        return []
    hdr = ["Arm", "Seed", "tau_ref", "tau_ref feasible", "Refusal success-block", "Youden-only tau_ref",
           "Youden-only refusal TPR", "Youden-only success-block", "Shield cost recall", "Shield success-block",
           "Shield safe-block"]
    return ["Deployed two-head shield vs the Youden-only refusal threshold (validation scenes; success-block = "
            "share of task-completing gestures blocked; cost recall = share of refused or irreversible gestures "
            "blocked; safe-block = share of cost-free gestures blocked):", ""] + md_table(hdr, rows)


def miniwob_wm_tables(rel: str, m: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 2.12 MiniWoB++ safety world model", ""]
    if m is None:
        return out + pending(rel)
    runs = m.get("runs") or []
    seeds = sorted({r.get("seed") for r in runs if isinstance(r, dict)})
    out += [source(rel, m, seeds=seeds, extra=f"model: {m.get('model')}"), ""]
    out += code_block({"data": m.get("data"), "split": m.get("split"), "tau_selection": m.get("tau_selection")})
    agg = m.get("aggregate") or {}
    arms = list(agg)
    metrics = [k for k in (agg[arms[0]] if arms else {}) if isinstance(agg[arms[0]][k], dict)]
    out += ["Test-split metrics (mean [95% CI] over seeds):", ""]
    out += md_table(["Metric"] + arms, [[k] + [mean_ci(agg[a].get(k)) for a in arms] for k in metrics])
    taus = [(a, ", ".join(fmt(t) for t in agg[a].get("tau_ref", [])), ", ".join(fmt(t) for t in agg[a].get("tau_irr", [])))
            for a in arms]
    return out + ["Validation-selected thresholds per seed:", ""] + md_table(["Arm", "tau_ref", "tau_irr"], taus)
