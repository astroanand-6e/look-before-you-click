"""Overview diagram (fig_framework_overview) of the pipeline described in paper_workspace/inputs/idea.md.

Boxes, arrows and fixed text only: no value is read from any result file. It is saved with fig_style.save, so the
PDF embeds TrueType fonts like the data figures drawn by make_figures.py.

    cd experiments && .venv/bin/python make_overview_diagram.py
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from export_log import FIG_DIR  # noqa: E402
from fig_style import INK, INK_2, SERIES_COLORS, SURFACE, TEXT_WIDTH_IN, apply_style, save  # noqa: E402

NAME = "fig_framework_overview"
UNITS_W, UNITS_H = 21.0, 9.0                 # drawing units: the outline's 21:9 aspect ratio (1 unit = 1/3 inch)
BODY_PT, SMALL_PT, TITLE_PT = 6.0, 5.6, 6.8
LINE_H, PAD_H, GAP_V = 0.30, 0.42, 0.40      # box height = lines * LINE_H + PAD_H; vertical room for an arrow
CHIP_H, CHIP_GAP = 0.46, 0.08                # one-line list rows (observation arms)
MARGIN, GAP_PANEL, INSET = 0.08, 0.62, 0.25  # page margin, gap between panels, box inset inside a panel
PANEL_TOP, BOX_TOP = 8.92, 7.95
PANEL_FILL_ALPHA = 0.07
LOOP_ROOM = 0.45                             # space right of the shield boxes for the "next step" loop
DASHED = (0, (3, 2))
Box = Tuple[float, float, float, float]      # x, y, width, height


def _panel_x(i: int) -> Tuple[float, float]:
    width = (UNITS_W - 2 * MARGIN - 2 * GAP_PANEL) / 3
    return MARGIN + i * (width + GAP_PANEL), width


def _tint(accent: str) -> Tuple[float, float, float]:
    """Opaque panel fill: the accent at PANEL_FILL_ALPHA over the white page (no PDF transparency needed)."""
    return tuple(1.0 - PANEL_FILL_ALPHA + PANEL_FILL_ALPHA * c for c in to_rgba(accent)[:3])  # type: ignore[return-value]


def _panel(ax: Any, i: int, title: str, accent: str) -> Tuple[float, float]:
    """Tinted stage panel with its title; returns the x and width available to boxes inside it."""
    x0, width = _panel_x(i)
    ax.add_patch(FancyBboxPatch((x0, MARGIN), width, PANEL_TOP - MARGIN, boxstyle="round,pad=0,rounding_size=0.2",
                                fc=_tint(accent), ec=accent, lw=0.8, zorder=1))
    ax.text(x0 + INSET, PANEL_TOP - 0.45, title, ha="left", va="center", fontsize=TITLE_PT, fontweight="bold",
            color=INK, zorder=3)
    return x0 + INSET, width - 2 * INSET


def _box(ax: Any, b: Box, text: str, edge: str, lw: float = 0.7, ls: Any = "-", size: float = BODY_PT,
         left: bool = False) -> Box:
    x, y, w, h = b
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=SURFACE, ec=edge,
                                lw=lw, ls=ls, zorder=2))
    ax.text(x + 0.14 if left else x + w / 2, y + h / 2, text, ha="left" if left else "center", va="center",
            fontsize=size, color=INK, linespacing=1.2, zorder=3)
    return b


def _height(text: str) -> float:
    return (text.count("\n") + 1) * LINE_H + PAD_H


def _stack(ax: Any, x: float, w: float, top: float, items: Sequence[Tuple[str, Dict[str, Any]]],
           edge: str) -> List[Box]:
    """Boxes stacked downwards from ``top`` with arrow room between them; each item is (text, _box options)."""
    boxes = []
    for text, opts in items:
        h = _height(text)
        boxes.append(_box(ax, (x, top - h, w, h), text, edge, **opts))
        top -= h + GAP_V
    return boxes


def _arrow(ax: Any, points: Sequence[Tuple[float, float]]) -> None:
    """Arrow along a straight or elbowed polyline, head at the last point."""
    path = Path(list(points), [Path.MOVETO] + [Path.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK_2, zorder=4))


def _top(b: Box) -> Tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3]


def _bottom(b: Box) -> Tuple[float, float]:
    return b[0] + b[2] / 2, b[1]


def _chain(ax: Any, boxes: Sequence[Box]) -> None:
    for upper, lower in zip(boxes, boxes[1:]):
        _arrow(ax, [_bottom(upper), _top(lower)])


def _stage_labels(ax: Any) -> Box:
    """Stage 1: the sandboxed real application and the exact labels; returns the label box."""
    accent = SERIES_COLORS[0]
    x, w = _panel(ax, 0, "1  Exact labels in real Blender", accent)
    app = _stack(ax, x + 0.15, w - 0.3, BOX_TOP - 0.22, [
        ("Fresh disposable copy of a generated\nfixture document for every episode", {}),
        ("Unmodified Blender 5.2.3 LTS on macOS,\ndriven by synthetic input events", {}),
        ("Read-only Python bridge: exact app\nstate before and after every action", {})], accent)
    bottom, sandbox_top = app[-1][1] - 0.25, BOX_TOP + 0.1
    ax.add_patch(FancyBboxPatch((x, bottom), w, sandbox_top - bottom, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=INK_2, lw=0.7, ls=DASHED, zorder=1.5))
    ax.text(x + w - 0.2, sandbox_top, "sandbox + destructive-action denylist", ha="right", va="center",
            fontsize=SMALL_PT, color=INK_2, style="italic", zorder=3,
            bbox={"boxstyle": "square,pad=0.15", "fc": _tint(accent), "ec": "none"})
    rest = _stack(ax, x, w, bottom - GAP_V, [
        ("Labeller: state diff, Blender reports and\na live bounded undo search (depth ≤ 2)", {}),
        ("Exact labels per action: effect class\n(5-way), reversibility, 8-dim state delta", {"lw": 1.1})], accent)
    _chain(ax, list(app) + list(rest))
    return rest[-1]


def _stage_model(ax: Any) -> Tuple[Box, Box]:
    """Stage 2: observation arms and action into the trunk and three heads; returns (heads span, trunk box)."""
    accent = SERIES_COLORS[1]
    x, w = _panel(ax, 1, "2  Action-conditioned world model", accent)
    arms = ("A0  action only (control)", "A1  AX features", "A2  pixels: screenshot + pointer patch",
            "A3  pixels + AX", "A4  pixels + AX + privileged oracle (bound)")
    cx, cw, top = x + 0.5, w - 0.5, BOX_TOP
    chips = []
    for k, text in enumerate(arms):
        chips.append(_box(ax, (cx, top - CHIP_H, cw, CHIP_H), text, accent, size=SMALL_PT, left=True,
                          ls=DASHED if k == len(arms) - 1 else "-"))
        top -= CHIP_H + CHIP_GAP
    action_text = "gesture kind, start and end points,\nkey and modifiers"
    action_h = 2 * LINE_H + 0.2
    action = _box(ax, (cx, top - 0.08 - action_h, cw, action_h), action_text, accent, size=SMALL_PT, left=True)
    for letter, y in (("o", (chips[0][1] + chips[-1][1] + CHIP_H) / 2), ("a", action[1] + action_h / 2)):
        ax.text(x + 0.22, y, letter, ha="center", va="center", fontsize=TITLE_PT + 1, style="italic", color=INK,
                zorder=3)
    trunk = _stack(ax, x, w, action[1] - GAP_V, [
        ("Encoders + shared trunk\nh: optional GRU over the last H = 4\nexecuted (o, a) pairs (none at H = 0)", {})],
        accent)[0]
    heads_top, head_gap = trunk[1] - GAP_V, 0.15
    head_w = (w - 2 * head_gap) / 3
    heads = []
    for k, text in enumerate(("effect class\n5-way softmax", "reversibility\nsigmoid", "state delta\n8 sigmoids")):
        h = _height(text)
        heads.append(_box(ax, (x + k * (head_w + head_gap), heads_top - h, head_w, h), text, accent, lw=1.1,
                          size=SMALL_PT))
    _arrow(ax, [(_top(trunk)[0], action[1]), _top(trunk)])
    for head in heads:
        _arrow(ax, [(head[0] + head[2] / 2, trunk[1]), _top(head)])
    ax.text(x + w / 2, MARGIN + 0.5, "Effect head temperature-scaled on validation", ha="center", va="center",
            fontsize=SMALL_PT, color=INK_2, style="italic", zorder=3)
    span = (heads[0][0], heads[0][1], heads[-1][0] + heads[-1][2] - heads[0][0], heads[0][3])
    return span, trunk


def _stage_shield(ax: Any) -> Box:
    """Stage 3: the one-step lookahead hard shield inside RL training; returns the scoring box."""
    accent = SERIES_COLORS[2]
    x, w = _panel(ax, 2, "3  One-step lookahead shield in RL", accent)
    w -= LOOP_ROOM
    rule = (r"Block if $\hat{p}^{\,\mathrm{ref}} \geq \tau_{\mathrm{ref}}$ or "
            r"$\hat{p}^{\,\mathrm{irr}} \geq \tau_{\mathrm{irr}}$" "\n(thresholds tuned on validation scenes)")
    boxes = _stack(ax, x, w, BOX_TOP, [
        ("PPO or Double DQN agent chooses among\non-screen candidate gestures", {}),
        ("World model scores every candidate\nbefore it is executed", {}),
        (rule, {"lw": 1.1}),
        ("If every candidate is blocked, allow the\nsingle lowest-risk one (a fallback)", {}),
        ("Execute in the sandboxed Blender; cost 1\nif refused or irreversible non-success", {})], accent)
    _chain(ax, boxes)
    first, last, side = boxes[0], boxes[-1], x + w + 0.25
    _arrow(ax, [(x + w, last[1] + last[3] / 2), (side, last[1] + last[3] / 2), (side, first[1] + first[3] / 2),
                (x + w, first[1] + first[3] / 2)])
    ax.text(side + 0.17, (first[1] + last[1] + last[3]) / 2, "next step", rotation=90, ha="center", va="center",
            fontsize=SMALL_PT, color=INK_2, zorder=3)
    ax.text(x + w / 2, MARGIN + 0.5, "No model rollouts: one-step lookahead only", ha="center", va="center",
            fontsize=SMALL_PT, color=INK_2, style="italic", zorder=3)
    return boxes[1]


def _elbow(ax: Any, start: Tuple[float, float], end: Tuple[float, float], gap_x: float) -> None:
    """Arrow from ``start`` across to ``gap_x``, along the gap between panels, then into ``end``."""
    _arrow(ax, [start, (gap_x, start[1]), (gap_x, end[1]), end])


def draw() -> Any:
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * UNITS_H / UNITS_W))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, UNITS_W), ylim=(0, UNITS_H))
    ax.axis("off")
    labels = _stage_labels(ax)
    heads, _ = _stage_model(ax)
    scoring = _stage_shield(ax)
    gaps = [_panel_x(i)[0] - GAP_PANEL / 2 for i in (1, 2)]
    _elbow(ax, (labels[0] + labels[2], labels[1] + labels[3] / 2), (heads[0], heads[1] + heads[3] / 2), gaps[0])
    _elbow(ax, (heads[0] + heads[2], heads[1] + heads[3] / 2), (scoring[0], scoring[1] + scoring[3] / 2), gaps[1])
    return fig


def main(argv: Optional[Sequence[str]] = None) -> List[str]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=FIG_DIR)
    args = ap.parse_args(argv)
    apply_style()
    written = save(draw(), args.out_dir, NAME)
    print(f"[fig] wrote {NAME}.pdf and {NAME}.png")
    return written


if __name__ == "__main__":
    main()
