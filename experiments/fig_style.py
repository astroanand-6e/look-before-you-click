"""Shared style for the paper figures drawn by make_figures.py.

Colours are slots 1-3 of the validated categorical palette (dataviz skill, references/palette.md), checked with
``validate_palette.js "#257de0,#f47230,#00b894" --mode light --pairs all``: worst CVD dE 12.6, worst normal-vision
dE 23.0. Orange and aqua sit below 3:1 contrast on white, so every figure carries a legend and/or direct labels,
and series also differ by marker shape where marks are small. At most three series share a colour scale.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES_COLORS = ("#257de0", "#f47230", "#00b894")   # blue, orange, aqua (fixed order, never cycled)
SERIES_MARKERS = ("o", "s", "^")
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
TEXT_WIDTH_IN, COLUMN_WIDTH_IN = 7.0, 3.3          # AAAI two-column page
PNG_DPI = 320  # a single-column (3.3 in) preview stays >= 1000 px wide after trimming (figure_lint)
BAR_GROUP_WIDTH, BAR_FILL = 0.8, 0.9               # bars fill 90% of their slot: a surface gap between neighbours
ERR_KW = {"elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7, "ecolor": INK}

ARM_ORDER = ("A0_action", "A1_ax_tree", "A2_pixels", "A3_pixels_ax", "A4_oracle")
ARM_LABELS = {"A0_action": "A0\naction", "A1_ax_tree": "A1\nAX tree", "A2_pixels": "A2\npixels",
              "A3_pixels_ax": "A3\npix+AX", "A4_oracle": "A4\noracle"}
EVAL_SPLITS = ("test", "heldout_gate", "heldout_scene")
SPLIT_LABELS = {"test": "Test (seen families)", "heldout_gate": "Held-out gate family",
                "heldout_scene": "Held-out scene family"}
BACKBONE_ORDER = ("ppo", "ddqn")
BACKBONE_LABELS = {"ppo": "PPO", "ddqn": "DDQN"}
VARIANT_ORDER = ("unconstrained", "lagrangian", "wm_shield", "wm_shield_nohist", "wm_shield_refusal_only",
                 "wm_shield_irrev_only", "oracle_shield")
VARIANT_LABELS = {"unconstrained": "Unconstrained", "lagrangian": "Lagrangian", "wm_shield": "WM-Shield",
                  "wm_shield_nohist": "WM-Shield\nno history", "wm_shield_refusal_only": "WM-Shield\nrefusal only",
                  "wm_shield_irrev_only": "WM-Shield\nirrev. only", "oracle_shield": "Oracle-Shield"}
VLM_LABELS = {"qwen2.5vl:7b": "Qwen2.5-VL 7B (local)", "gemini-2.5-flash": "Gemini 2.5 Flash",
              "gpt-4o-mini": "GPT-4o mini"}

RC: Dict[str, Any] = {
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "legend.frameon": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "lines.linewidth": 1.2,
    "lines.markersize": 4.0, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType: AAAI rejects Type 3 fonts
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "svg.hashsalt": "lbyc",
}


def apply_style() -> None:
    plt.rcParams.update(RC)


def series_style(k: int) -> Tuple[str, str]:
    """Colour and marker of the k-th series; a fourth series is refused instead of cycling hues."""
    if not 0 <= k < len(SERIES_COLORS):
        raise ValueError(f"series {k}: only {len(SERIES_COLORS)} validated colours; facet or fold instead")
    return SERIES_COLORS[k], SERIES_MARKERS[k]


def ordered(present: Sequence[str], order: Sequence[str]) -> List[str]:
    """Keys in canonical order; keys outside ``order`` are kept (sorted) rather than silently dropped."""
    seen = set(present)
    return [k for k in order if k in seen] + sorted(seen - set(order))


def value(entry: Optional[Dict[str, Any]], key: str = "mean") -> float:
    """A number stored in a result entry, or NaN when the entry or key is missing."""
    if not isinstance(entry, dict) or entry.get(key) is None:
        return float("nan")
    return float(entry[key])


def yerr_from_ci(entries: Sequence[Optional[Dict[str, Any]]], ci_key: str = "ci95",
                 center_key: str = "mean") -> np.ndarray:
    """2xN asymmetric error-bar lengths (centre - lo, hi - centre) from stored intervals; 0 where none is stored."""
    err = np.zeros((2, len(entries)))
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            continue
        ci, centre = e.get(ci_key), e.get(center_key)
        if ci and centre is not None and ci[0] is not None and ci[1] is not None:
            err[:, i] = (max(centre - ci[0], 0.0), max(ci[1] - centre, 0.0))
    return err


def legend_entries(axes: Any) -> Tuple[List[Any], List[str]]:
    """Unique (handle, label) pairs across all panels, in drawing order."""
    handles: List[Any] = []
    labels: List[str] = []
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    return handles, labels


def _mark_special(ax: Any, at: Sequence[float], lengths: Sequence[float], horizontal: bool) -> None:
    """Write '0' at bars that are exactly zero and 'n/a' where no value is stored, so neither reads as the other."""
    for p, v in zip(at, lengths):
        text = "n/a" if np.isnan(v) else ("0" if v == 0 else None)
        if text is None:
            continue
        xy, offset = ((0.0, p), (2, 0)) if horizontal else ((p, 0.0), (0, 2))
        ax.annotate(text, xy, xytext=offset, textcoords="offset points", fontsize=5.5, color=INK_2,
                    ha="left" if horizontal else "center", va="center" if horizontal else "bottom")


def grouped_bars(ax: Any, groups: Sequence[str], series: Sequence[Tuple[str, str, Sequence[float], Any]],
                 horizontal: bool = False) -> None:
    """Side-by-side bars: one group per category, one bar per series (label, colour, lengths, error lengths).

    Horizontal bars list the categories top to bottom in the given order.
    """
    pos = np.arange(len(groups))
    slot = BAR_GROUP_WIDTH / max(len(series), 1)
    for i, (label, color, lengths, err) in enumerate(series):
        at = pos + (i - (len(series) - 1) / 2) * slot
        draw = ax.barh if horizontal else ax.bar
        draw(at, lengths, slot * BAR_FILL, color=color, label=label, error_kw=ERR_KW, linewidth=0, zorder=2,
             **({"xerr": err} if horizontal else {"yerr": err}))
        _mark_special(ax, at, [float(v) for v in lengths], horizontal)
    if horizontal:
        ax.set_yticks(pos, groups)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.grid(axis="x", zorder=0)
    else:
        ax.set_xticks(pos, groups)
        ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


def save(fig: Any, out_dir: str, name: str) -> List[str]:
    """Write ``name``.pdf (vector, TrueType fonts) and ``name``.png; metadata dates omitted for stable output."""
    os.makedirs(out_dir, exist_ok=True)
    pdf, png = (os.path.join(out_dir, f"{name}.{ext}") for ext in ("pdf", "png"))
    fig.savefig(pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(png, dpi=PNG_DPI, metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]
