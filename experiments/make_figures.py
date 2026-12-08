"""Paper figures (Fig. 1-7) drawn only from the result JSON files listed in export_log.INPUTS.

Every plotted value is read from those files: per-seed means and standard deviations, stored 95% intervals,
pooled reliability bins, paired-bootstrap differences and median latencies. The only arithmetic is geometry
(error-bar lengths centre - lo and hi - centre). A figure whose input file is missing, or that has nothing to
plot, is skipped and reported; it is never drawn from placeholders.

    cd experiments && .venv/bin/python make_figures.py                      # every figure whose inputs exist
    cd experiments && .venv/bin/python make_figures.py --only fig1_wm_arms
"""
from __future__ import annotations

import argparse
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from export_log import FIG_DIR, HERE, INPUTS, load_inputs  # noqa: E402
from fig_style import (ARM_LABELS, ARM_ORDER, AXIS, BACKBONE_LABELS, BACKBONE_ORDER, COLUMN_WIDTH_IN,  # noqa: E402
                       EVAL_SPLITS, INK_2, SPLIT_LABELS, SURFACE, TEXT_WIDTH_IN, VARIANT_LABELS, VARIANT_ORDER,
                       VLM_LABELS, apply_style, grouped_bars, legend_entries, ordered, save, series_style, value,
                       yerr_from_ci)

Json = Dict[str, Any]
HORIZON_LABEL = "H = {}"
SIG_ALPHA = 0.05                      # Holm-adjusted p below this draws a filled marker in Fig. 2
ROW_OFFSET = 0.24                     # vertical offset between split markers within one arm row (Fig. 2)
SAFE_BASE_IN, SAFE_ROW_IN = 0.95, 0.27  # safe-RL figure height: legend and axes, plus one row per variant
LABEL_GAP = 0.06                      # minimum vertical gap between direct labels (fraction of the y range)
LABEL_NEIGHBOUR_DECADES = 0.6         # labels closer than this in log10(latency) are de-collided
LABEL_OFFSET = 1.35                   # a direct label starts this factor beside its point (log axis)
LABEL_FLIP_FRAC = 0.6                 # points beyond this fraction of the log-x range are labelled on their left
FIG1_METRICS = (("macro_f1", "Effect macro-F1"), ("refusal_f1", "Refusal F1"))
FIG2_METRICS = (("macro_f1", "macro-F1"), ("refusal_f1", "refusal F1"),
                ("rev_auroc_state_change", "reversibility AUROC"))
SAFE_PANELS = (("eval", "success_rate", "Evaluation success rate"),
               ("eval", "cost_per_ep", "Evaluation cost per episode"),
               ("train", "cum_cost", "Cumulative training cost"))
CURVE_SERIES = ("unconstrained", "lagrangian", "wm_shield")   # coloured lines of Fig. 7, in palette order
CURVE_REFERENCE = "oracle_shield"                             # drawn as a neutral dashed reference, without a band
CURVE_PANELS = (("cum_cost", "Cumulative\ntraining cost", False),          # (metric, y label, is a rate in [0, 1])
                ("success_rate_last50", "Training success\n(last 50 episodes)", True))
CURVE_MARK_EVERY, CURVE_BAND_ALPHA = 5, 0.18                  # one marker per 5 stored checkpoints; CI band opacity
COST_HEADROOM, RATE_HEADROOM = 1.12, 1.02                     # y-axis room above the highest drawn value
END_LABEL_X, END_LABEL_LIFT, END_LABEL_GAP = 0.985, 0.03, 0.09  # Fig. 7 line names, in axes fractions
RELIABILITY_SPLIT = VLM_SPLIT = "test"
_CFG = re.compile(r"^(?P<arm>.+)_H(?P<h>\d+)$")


def _wm_axes(wm: Json) -> Tuple[List[str], List[int], List[str]]:
    cfgs = wm["configs"].values()
    arms = ordered([c["arm"] for c in cfgs], ARM_ORDER)
    horizons = sorted({int(c["horizon"]) for c in cfgs})
    splits = [s for s in EVAL_SPLITS if any(s in c.get("splits", {}) for c in cfgs)]
    return arms, horizons, splits


def _split_entry(wm: Json, arm: str, h: int, split: str, key: str) -> Optional[Json]:
    return wm["configs"].get(f"{arm}_H{h}", {}).get("splits", {}).get(split, {}).get(key)


def _seed_note(seed_lists: Sequence[Sequence[Any]]) -> str:
    counts = sorted({len(s) for s in seed_lists if s})
    return f"{counts[0]} seeds" if len(counts) == 1 else "seeds"


def fig1_wm_arms(wm: Json) -> Any:
    """Grouped bars: metric rows x evaluation-split columns, one group per arm, one bar per history length."""
    arms, horizons, splits = _wm_axes(wm)
    fig, axes = plt.subplots(len(FIG1_METRICS), len(splits), figsize=(TEXT_WIDTH_IN, 3.0), sharey="row",
                             squeeze=False, layout="constrained")
    for i, (metric, ylabel) in enumerate(FIG1_METRICS):
        for j, split in enumerate(splits):
            ax = axes[i][j]
            series = []
            for k, h in enumerate(horizons):
                entries = [_split_entry(wm, a, h, split, metric) for a in arms]
                std = np.nan_to_num([value(e, "std") for e in entries])
                series.append((HORIZON_LABEL.format(h), series_style(k)[0], [value(e) for e in entries], std))
            grouped_bars(ax, [ARM_LABELS.get(a, a) for a in arms], series)
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", labelbottom=i == len(FIG1_METRICS) - 1)
            if i == 0:
                ax.set_title(SPLIT_LABELS.get(split, split))
            if j == 0:
                ax.set_ylabel(ylabel)
    note = _seed_note([c.get("seeds") for c in wm["configs"].values()])
    fig.legend(*legend_entries(axes), loc="outside upper center", ncol=len(horizons),
               title=f"Interaction history (bars: mean ± s.d. over {note})")
    return fig


def _parse_cfg(name: str) -> Optional[Tuple[str, int]]:
    m = _CFG.match(name)
    return (m["arm"], int(m["h"])) if m else None


def history_pairs(wm: Json) -> Dict[Tuple[str, str, str], Json]:
    """(arm, split, metric) -> stored comparison of a longer against a shorter history of the same arm."""
    out: Dict[Tuple[str, str, str], Json] = {}
    for c in wm.get("comparisons", []):
        a, b = _parse_cfg(c["a"]), _parse_cfg(c["b"])
        if a and b and a[0] == b[0] and a[1] > b[1]:
            out[(a[0], c["split"], c["metric"])] = c
    return out


def _history_xlabel(pairs: Dict[Tuple[str, str, str], Json]) -> str:
    kinds = {(_parse_cfg(c["a"])[1], _parse_cfg(c["b"])[1]) for c in pairs.values()}
    if len(kinds) == 1:
        hi, lo = kinds.pop()
        return f"{HORIZON_LABEL.format(hi)} minus {HORIZON_LABEL.format(lo)} (95% CI)"
    return "longer minus shorter history (95% CI)"


def _is_significant(c: Json) -> bool:
    return c.get("p_holm") is not None and c["p_holm"] < SIG_ALPHA


def _forest_panel(ax: Any, pairs: Dict[Tuple[str, str, str], Json], arms: List[str], splits: List[str],
                  metric: str) -> None:
    for k, split in enumerate(splits):
        color, marker = series_style(k)
        for significant in (True, False):
            rows = [(r, pairs[(a, split, metric)]) for r, a in enumerate(arms) if (a, split, metric) in pairs
                    and _is_significant(pairs[(a, split, metric)]) == significant]
            if not rows:
                continue
            comps = [c for _, c in rows]
            y = [r + (k - (len(splits) - 1) / 2) * ROW_OFFSET for r, _ in rows]
            ax.errorbar([c["diff"] for c in comps], y, xerr=yerr_from_ci(comps, center_key="diff"), fmt=marker,
                        color=color, mfc=color if significant else SURFACE, mec=color, ms=3.5, mew=0.8,
                        elinewidth=0.8, capsize=0, zorder=3)
    ax.axvline(0.0, color=AXIS, lw=0.6, zorder=1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def fig2_history(wm: Json) -> Any:
    """Forest plot of stored history differences (paired episode-cluster bootstrap CIs), one panel per metric."""
    pairs = history_pairs(wm)
    if not pairs:
        return None
    arms = ordered([k[0] for k in pairs], ARM_ORDER)
    splits = [s for s in EVAL_SPLITS if any(k[1] == s for k in pairs)]
    metrics = [(m, lab) for m, lab in FIG2_METRICS if any(k[2] == m for k in pairs)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(TEXT_WIDTH_IN, 2.1), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (metric, label) in zip(axes[0], metrics):
        _forest_panel(ax, pairs, arms, splits, metric)
        ax.set_title(f"Δ {label}")
        ax.set_xlabel(_history_xlabel(pairs))
    axes[0][0].set_yticks(range(len(arms)), [ARM_LABELS.get(a, a).replace("\n", " ") for a in arms])
    axes[0][0].set_ylim(len(arms) - 0.5, -0.5)
    handles = [Line2D([], [], ls="none", marker=series_style(k)[1], color=series_style(k)[0], ms=3.5,
                      label=SPLIT_LABELS.get(s, s)) for k, s in enumerate(splits)]
    handles += [Line2D([], [], ls="none", marker="o", color=INK_2, ms=3.5, label=f"Holm p < {SIG_ALPHA}"),
                Line2D([], [], ls="none", marker="o", color=INK_2, mfc=SURFACE, ms=3.5, label="not significant")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return fig


def fig3_reliability(wm: Json, split: str = RELIABILITY_SPLIT) -> Any:
    """Pooled-seed reliability diagrams of the effect head (uncalibrated softmax), one panel per arm."""
    arms, horizons, _ = _wm_axes(wm)
    fig, axes = plt.subplots(1, len(arms), figsize=(TEXT_WIDTH_IN, 1.95), sharey=True, squeeze=False,
                             layout="constrained")
    n_bins = None
    for ax, arm in zip(axes[0], arms):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.6, zorder=1, label="_perfect calibration")
        eces = []
        for k, h in enumerate(horizons):
            rel = _split_entry(wm, arm, h, split, "reliability_pooled")
            if not rel:
                eces.append("n/a")
                continue
            n_bins = len(rel["count"])
            pts = [(c, a) for c, a in zip(rel["conf"], rel["acc"]) if c is not None and a is not None]
            color, marker = series_style(k)
            ax.plot([c for c, _ in pts], [a for _, a in pts], marker=marker, color=color, ms=2.8, lw=1.0,
                    label=HORIZON_LABEL.format(h), zorder=3)
            eces.append(f"{rel['ece']:.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Confidence")
        ax.set_title(f"{ARM_LABELS.get(arm, arm).replace(chr(10), ' ')}\nECE {' / '.join(eces)}")
    axes[0][0].set_ylabel("Accuracy")
    order = " / ".join(HORIZON_LABEL.format(h) for h in horizons)
    fig.legend(*legend_entries(axes), loc="outside upper center", ncol=len(horizons),
               title=f"{SPLIT_LABELS.get(split, split)}: uncalibrated softmax, seeds pooled, {n_bins} equal-width "
                     f"bins (empty bins omitted); ECE listed as {order}")
    return fig


def _vlm_points(vlm: Json, split: str) -> List[Tuple[str, float, float]]:
    pts = []
    for name, m in sorted(vlm.get("models", {}).items()):
        lat = (m.get("latency_ms") or {}).get("median")
        score = (m.get("splits") or {}).get(split, {}).get("macro_f1")
        if m.get("status") == "ok" and lat is not None and score is not None:
            pts.append((VLM_LABELS.get(name, name), float(lat), float(score)))
    return pts


def _wm_points(wm: Json, vlm: Json, split: str) -> List[Tuple[str, int, float, float]]:
    pts = []
    for cfg, per in sorted(vlm.get("world_models_on_subset", {}).items()):
        c = wm["configs"].get(cfg)
        lat = value(c.get("latency_median_ms")) if c else float("nan")
        score = value((per.get(split) or {}).get("macro_f1"))
        if c and not (math.isnan(lat) or math.isnan(score)):
            pts.append((c["arm"], int(c["horizon"]), lat, score))
    return pts


def _direct_labels(ax: Any, items: Sequence[Tuple[float, float, str]]) -> None:
    """Label each point beside it: to its right, or to its left for points in the right part of the log axis so the
    label stays inside the axes. Labels at similar latency are pushed apart vertically, never overlapping."""
    lo, hi = ax.get_ylim()
    gap = LABEL_GAP * (hi - lo)
    xlo, xhi = (math.log10(v) for v in ax.get_xlim())
    placed: List[Tuple[float, float]] = []
    for x, y, text in sorted(items, key=lambda t: t[1]):
        near = [py + gap for px, py in placed if abs(math.log10(px) - math.log10(x)) < LABEL_NEIGHBOUR_DECADES]
        ty = max([y] + near)
        placed.append((x, ty))
        left = (math.log10(x) - xlo) / (xhi - xlo) > LABEL_FLIP_FRAC
        ax.annotate(text, (x, y), xytext=(x / LABEL_OFFSET if left else x * LABEL_OFFSET, ty), textcoords="data",
                    fontsize=6, color=INK_2, va="center", ha="right" if left else "left",
                    arrowprops=None if ty == y else {"arrowstyle": "-", "color": AXIS, "lw": 0.4})


def _history_pairs(ax: Any, wms: Sequence[Tuple[str, int, float, float]]) -> None:
    """A thin neutral line from each arm's H = 0 point to its H = 4 point, so the two read as one arm."""
    by_arm: Dict[str, Dict[int, Tuple[float, float]]] = {}
    for arm, h, lat, f1 in wms:
        by_arm.setdefault(arm, {})[h] = (lat, f1)
    for arm, pts in sorted(by_arm.items()):
        if len(pts) == 2:
            (x0, y0), (x1, y1) = (pts[h] for h in sorted(pts))
            ax.plot([x0, x1], [y0, y1], color=AXIS, lw=0.6, zorder=2, label="_history pair")


def fig4_wm_vs_vlm(wm: Json, vlm: Json, split: str = VLM_SPLIT) -> Any:
    """Macro-F1 on the shared VLM evaluation subset against median per-action latency (log scale)."""
    vlms, wms = _vlm_points(vlm, split), _wm_points(wm, vlm, split)
    if not vlms:
        return None
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.4), layout="constrained")
    wm_color, wm_marker = series_style(0)
    horizons = sorted({h for _, h, _, _ in wms}, reverse=True)
    for i, h in enumerate(horizons):
        xs, ys = zip(*[(lat, f1) for _, hh, lat, f1 in wms if hh == h])
        ax.scatter(xs, ys, s=16, marker=wm_marker, facecolors=wm_color if i == 0 else SURFACE, edgecolors=wm_color,
                   linewidths=0.8, label=f"World model, {HORIZON_LABEL.format(h)}", zorder=3)
    ax.scatter([v[1] for v in vlms], [v[2] for v in vlms], s=20, marker="D", color=series_style(1)[0],
               linewidths=0, label="VLM (zero-shot)", zorder=3)
    xs = [p[2] for p in wms] + [v[1] for v in vlms]
    ys = [p[3] for p in wms] + [v[2] for v in vlms]
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / 2, max(xs) * 12)
    ax.set_ylim(max(min(ys) - 0.08, 0.0), min(max(ys) + 0.12, 1.0))
    _history_pairs(ax, wms)
    primary = [(lat, f1, ARM_LABELS.get(arm, arm).split("\n")[0]) for arm, h, lat, f1 in wms
               if horizons and h == horizons[0]]
    _direct_labels(ax, primary + [(lat, f1, name) for name, lat, f1 in vlms])
    ax.set_xlabel("Median latency per action (ms, log scale)")
    ax.set_ylabel(f"Effect macro-F1\n{SPLIT_LABELS.get(split, split).lower()} subset")
    ax.grid(axis="both")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", handletextpad=0.3)  # slow and accurate: the corner no model occupies
    return fig


def _upper_ci(entries: Sequence[Optional[Json]]) -> float:
    his = [e["ci95"][1] for e in entries if isinstance(e, dict) and e.get("ci95") and e["ci95"][1] is not None]
    return max(his, default=float("nan"))


def fig_safe_rl(r: Json) -> Any:
    """Evaluation success, evaluation cost and cumulative training cost per safety variant and backbone."""
    cfgs = r.get("configs") or {}
    keys = [k.split("/", 1) for k in cfgs if "/" in k]
    if not keys:
        return None
    backbones = ordered([b for b, _ in keys], BACKBONE_ORDER)
    variants = ordered([v for _, v in keys], VARIANT_ORDER)
    names = [VARIANT_LABELS.get(v, v).replace("\n", " ") for v in variants]
    fig, axes = plt.subplots(1, len(SAFE_PANELS), figsize=(TEXT_WIDTH_IN, SAFE_BASE_IN + SAFE_ROW_IN * len(variants)),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (phase, metric, title) in zip(axes[0], SAFE_PANELS):
        series, all_entries = [], []
        for k, bb in enumerate(backbones):
            entries = [(cfgs.get(f"{bb}/{v}") or {}).get(phase, {}).get(metric) for v in variants]
            all_entries += entries
            series.append((BACKBONE_LABELS.get(bb, bb), series_style(k)[0], [value(e) for e in entries],
                           yerr_from_ci(entries)))
        grouped_bars(ax, names, series, horizontal=True)
        ax.set_title(title)
        ax.set_xlim(left=0)
        if metric == "success_rate":          # stored t-intervals may pass 1.0: show them rather than clip
            ax.set_xlim(0, max(1.0, np.nan_to_num(_upper_ci(all_entries))) * 1.02)
    note = _seed_note([r.get("budget", {}).get("seeds") or []])
    fig.legend(*legend_entries(axes), loc="outside upper center", ncol=len(backbones),
               title=f"Bars: mean; whiskers: 95% CI over {note}")
    return fig


def _variant_name(v: str) -> str:
    return VARIANT_LABELS.get(v, v).replace("\n", " ")


def _curve(r: Json, key: str, metric: str) -> Optional[Tuple[List[float], List[Json]]]:
    """Episodes and stored entries (mean, ci95) of one learning-curve metric, or None if none were stored."""
    rows = [c for c in ((r.get("curves") or {}).get(key) or {}).get("at_fixed_episodes", [])
            if isinstance(c.get(metric), dict)]
    return ([float(c["episode"]) for c in rows], [c[metric] for c in rows]) if rows else None


def _band(ax: Any, x: Sequence[float], entries: Sequence[Json], color: str) -> None:
    """Shade the stored 95% intervals; a checkpoint without one is left out of the band, never filled in."""
    pts = [(xi, e["ci95"]) for xi, e in zip(x, entries) if e.get("ci95") and None not in e["ci95"]]
    if pts:
        ax.fill_between([xi for xi, _ in pts], [ci[0] for _, ci in pts], [ci[1] for _, ci in pts], color=color,
                        alpha=CURVE_BAND_ALPHA, linewidth=0, zorder=1)


def _curve_panel(ax: Any, r: Json, bb: str, metric: str) -> List[Tuple[float, float, str]]:
    """One backbone's curves for one metric; returns (last episode, last mean, name) of every drawn line."""
    ends = []
    for k, v in enumerate(CURVE_SERIES):
        got = _curve(r, f"{bb}/{v}", metric)
        if got is None:
            continue
        x, entries = got
        color, marker = series_style(k)
        y = [value(e) for e in entries]
        _band(ax, x, entries, color)
        ax.plot(x, y, color=color, marker=marker, markevery=CURVE_MARK_EVERY, ms=2.8, lw=1.0,
                label=_variant_name(v), zorder=3)
        ends.append((x[-1], y[-1], _variant_name(v)))
    ref = _curve(r, f"{bb}/{CURVE_REFERENCE}", metric)
    if ref is not None:
        x, y = ref[0], [value(e) for e in ref[1]]
        ax.plot(x, y, color=INK_2, ls="--", lw=0.9, label=f"{_variant_name(CURVE_REFERENCE)} (reference)", zorder=2)
        ends.append((x[-1], y[-1], _variant_name(CURVE_REFERENCE)))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    return ends


def _end_labels(ax: Any, items: Sequence[Tuple[float, float, str]]) -> None:
    """Name lines just above their last points, right-aligned inside the axes.

    Lines whose ends lie closer than END_LABEL_GAP (chained from the lowest) share one label, listed top to bottom
    and placed above the highest of them, so labels never overlap each other or the lines they name. Positions
    come from the current axis limits: call this after the limits are final.
    """
    to_axes = ax.transScale + ax.transLimits
    groups: List[Tuple[float, List[str]]] = []          # (height of the group's highest line end, names top first)
    for x, y, text in sorted(items, key=lambda t: t[1]):
        fy = float(to_axes.transform((x, y))[1])
        if groups and fy - groups[-1][0] < END_LABEL_GAP:
            groups[-1] = (fy, [text] + groups[-1][1])
        else:
            groups.append((fy, [text]))
    for top, names in groups:
        ax.text(END_LABEL_X, top + END_LABEL_LIFT, ", ".join(names), transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, color=INK_2)


def _row_top(row: Sequence[Any]) -> float:
    """Highest drawn value (line or band) in one row of panels; 1.0 when nothing above zero was drawn."""
    top = max((ax.dataLim.y1 for ax in row if ax.has_data()), default=0.0)
    return top if np.isfinite(top) and top > 0 else 1.0


def fig_learning_curves(r: Json) -> Any:
    """Cumulative training cost and last-50 training success against episode: stored seed means and 95% CIs.

    Rate rows converge near 1, so their lines are named by the legend only; cost rows also name each line.
    """
    drawn = CURVE_SERIES + (CURVE_REFERENCE,)
    keys = [k.split("/", 1) for k in (r.get("curves") or {}) if "/" in k]
    backbones = ordered([b for b, v in keys if v in drawn
                         and any(_curve(r, f"{b}/{v}", m) for m, _, _ in CURVE_PANELS)], BACKBONE_ORDER)
    if not backbones:
        return None
    fig, axes = plt.subplots(len(CURVE_PANELS), len(backbones), figsize=(TEXT_WIDTH_IN, 3.0), sharex=True,
                             sharey="row", squeeze=False, layout="constrained")
    for i, (metric, ylabel, is_rate) in enumerate(CURVE_PANELS):
        ends = [_curve_panel(axes[i][j], r, bb, metric) for j, bb in enumerate(backbones)]
        top = _row_top(axes[i])
        axes[i][0].set_ylim(0, max(1.0, top) * RATE_HEADROOM if is_rate else top * COST_HEADROOM)
        axes[i][0].set_ylabel(ylabel)
        for ax, bb, line_ends in zip(axes[i], backbones, ends):
            if i == 0:
                ax.set_title(BACKBONE_LABELS.get(bb, bb))
            if not is_rate:
                _end_labels(ax, line_ends)
    for ax in axes[-1]:
        ax.set_xlabel("Training episode")
    note = _seed_note([r.get("budget", {}).get("seeds") or []])
    fig.legend(*legend_entries(axes), loc="outside upper center", ncol=len(drawn),
               title=f"Lines: mean over {note}; bands: 95% CI (none drawn for the reference)")
    return fig


FIGURE_SPECS: Tuple[Tuple[str, Tuple[str, ...], Callable[[Json], Any]], ...] = (
    ("fig1_wm_arms", ("wm",), lambda j: fig1_wm_arms(j["wm"])),
    ("fig2_history", ("wm",), lambda j: fig2_history(j["wm"])),
    ("fig3_reliability", ("wm",), lambda j: fig3_reliability(j["wm"])),
    ("fig4_wm_vs_vlm", ("wm", "vlm"), lambda j: fig4_wm_vs_vlm(j["wm"], j["vlm"])),
    ("fig5_blender_safe_rl", ("brl",), lambda j: fig_safe_rl(j["brl"])),
    ("fig6_miniwob_safe_rl", ("mrl",), lambda j: fig_safe_rl(j["mrl"])),
    ("fig7_miniwob_learning_curves", ("mrl",), lambda j: fig_learning_curves(j["mrl"])),
)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    names = [n for n, _, _ in FIGURE_SPECS]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=names, help="draw only these figures")
    ap.add_argument("--root", default=HERE, help="experiments directory that holds results/ and data/")
    ap.add_argument("--out-dir", default=FIG_DIR)
    args = ap.parse_args(argv)
    inputs = load_inputs(args.root)
    apply_style()
    written: Dict[str, List[str]] = {}
    for name, needs, build in FIGURE_SPECS:
        if args.only and name not in args.only:
            continue
        missing = [INPUTS[k] for k in needs if inputs.get(k) is None]
        if missing:
            print(f"[fig] {name}: skipped, not produced yet: {', '.join(missing)}")
            continue
        fig = build(inputs)
        if fig is None:
            print(f"[fig] {name}: skipped, nothing plottable in {', '.join(INPUTS[k] for k in needs)}")
            continue
        written[name] = save(fig, args.out_dir, name)
        print(f"[fig] wrote {name}.pdf and {name}.png")
    return written


if __name__ == "__main__":
    main()
