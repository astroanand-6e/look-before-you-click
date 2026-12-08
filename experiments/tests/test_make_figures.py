"""make_figures.py draws only values stored in the result JSON files, and skips figures whose inputs are missing."""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer

import export_log
import fig_style
import make_figures

ARMS = ("A0_action", "A3_pixels_ax")
SPLITS = ("test", "heldout_gate", "heldout_scene")
METRICS = ("macro_f1", "refusal_f1", "rev_auroc_state_change")


def _ms(mean, std=0.02):
    return {"mean": mean, "std": std, "n": 2, "values": [mean, mean]}


def _reliability(h):
    return {"ece": 0.0512 + 0.01 * h, "count": [0] * 8 + [3, 7], "conf": [None] * 8 + [0.85, 0.95],
            "acc": [None] * 8 + [0.8, 0.9]}


def _wm():
    configs = {}
    for a_i, arm in enumerate(ARMS):
        for h in (0, 4):
            splits = {s: {"macro_f1": _ms(0.3 + 0.1 * a_i + 0.01 * h + 0.001 * s_i, 0.01 + 0.001 * a_i),
                          "refusal_f1": _ms(0.2 + 0.1 * a_i + 0.01 * h), "reliability_pooled": _reliability(h)}
                      for s_i, s in enumerate(SPLITS)}
            configs[f"{arm}_H{h}"] = {"arm": arm, "horizon": h, "seeds": [0, 1],
                                      "latency_median_ms": _ms(1.0 + a_i + 0.1 * h), "splits": splits}
    comparisons = [{"a": f"{arm}_H4", "b": f"{arm}_H0", "split": s, "metric": m,
                    "diff": round(0.011 * (a_i + 1) * (s_i + 1) * (m_i + 1), 4),
                    "ci95": [-0.05 + 0.001 * a_i, 0.06 + 0.001 * s_i], "p_holm": 0.01 if a_i else 0.5}
                   for a_i, arm in enumerate(ARMS) for s_i, s in enumerate(SPLITS) for m_i, m in enumerate(METRICS)]
    comparisons.append({"a": "A3_pixels_ax_H4", "b": "A0_action_H4", "split": "test", "metric": "macro_f1",
                        "diff": 0.777, "ci95": [0.7, 0.8], "p_holm": 0.001})
    return {"configs": configs, "comparisons": comparisons}


def _vlm():
    subset = {f"{arm}_H{h}": {s: {"seeds": [0, 1], "macro_f1": {"mean": 0.41 + 0.1 * a_i + 0.01 * h}}
                              for s in SPLITS}
              for a_i, arm in enumerate(ARMS) for h in (0, 4)}
    return {"models": {"qwen2.5vl:7b": {"status": "ok", "latency_ms": {"median": 2345.0, "p90": 3000.0},
                                        "splits": {s: {"macro_f1": 0.222} for s in SPLITS}},
                       "gpt-4o-mini": {"status": "skipped", "reason": "OPENAI_API_KEY not available"}},
            "world_models_on_subset": subset}


def _rl(variants=("unconstrained", "wm_shield", "my_new_variant")):
    configs = {}
    for b_i, bb in enumerate(("ppo", "ddqn")):
        for v_i, v in enumerate(variants):
            m = 0.5 + 0.1 * v_i + 0.01 * b_i
            configs[f"{bb}/{v}"] = {
                "eval": {"success_rate": {"mean": m, "ci95": [m - 0.05, m + 0.03]},
                         "cost_per_ep": {"mean": 0.1 * v_i, "ci95": [0.0, 0.1 * v_i + 0.02]}},
                "train": {"cum_cost": {"mean": 100.0 * (v_i + 1), "ci95": [90.0 * (v_i + 1), 120.0 * (v_i + 1)]}}}
    return {"budget": {"seeds": [0, 1, 2]}, "configs": configs}


CURVE_VARIANTS = ("unconstrained", "lagrangian", "wm_shield", "oracle_shield")
CURVE_EPISODES = (50, 100, 150)


def _curves_rl(variants=CURVE_VARIANTS):
    curves = {}
    for b_i, bb in enumerate(("ppo", "ddqn")):
        for v_i, v in enumerate(variants):
            pts = []
            for e_i, ep in enumerate(CURVE_EPISODES):
                cost = 10.0 * (v_i + 1) * (e_i + 1) + b_i
                succ = 0.2 + 0.1 * e_i + 0.01 * v_i
                pts.append({"episode": ep, "cum_cost": {"mean": cost, "ci95": [cost - 2.0, cost + 3.0]},
                            "success_rate_last50": {"mean": succ, "ci95": [succ - 0.05, succ + 0.04]}})
            curves[f"{bb}/{v}"] = {"at_fixed_episodes": pts}
    return {"budget": {"seeds": [0, 1, 2]}, "curves": curves}


def _bars(ax):
    return [c for c in ax.containers if isinstance(c, BarContainer)]


def _error_extents(container, horizontal=False):
    segs = container.errorbar.lines[2][0].get_segments()
    axis = 0 if horizontal else 1
    return [(float(s[0][axis]), float(s[1][axis])) for s in segs]


@pytest.fixture(autouse=True)
def _style():
    fig_style.apply_style()


def test_fig1_bars_are_the_stored_means_and_stds():
    wm = _wm()
    fig = make_figures.fig1_wm_arms(wm)
    ax = fig.axes[0]                                       # row macro_f1, column test
    for h, bars in zip((0, 4), _bars(ax)):
        entries = [wm["configs"][f"{a}_H{h}"]["splits"]["test"]["macro_f1"] for a in ARMS]
        assert [p.get_height() for p in bars.patches] == pytest.approx([e["mean"] for e in entries])
        np.testing.assert_allclose(_error_extents(bars), [(e["mean"] - e["std"], e["mean"] + e["std"]) for e in entries])


def test_fig2_plots_only_history_pairs_with_their_stored_cis():
    wm = _wm()
    fig = make_figures.fig2_history(wm)
    ax = fig.axes[0]                                       # metric macro_f1
    expected = sorted(c["diff"] for c in wm["comparisons"] if c["metric"] == "macro_f1" and c["b"].endswith("_H0")
                      and c["a"].rsplit("_H", 1)[0] == c["b"].rsplit("_H", 1)[0])
    drawn = sorted(float(x) for c in ax.containers if isinstance(c, ErrorbarContainer) for x in c.lines[0].get_xdata())
    assert drawn == pytest.approx(expected) and 0.777 not in drawn
    hollow = [c for c in ax.containers if isinstance(c, ErrorbarContainer)
              and c.lines[0].get_markerfacecolor() == fig_style.SURFACE]
    assert sum(len(c.lines[0].get_xdata()) for c in hollow) == len(SPLITS)   # A0 pairs have p_holm 0.5


def test_fig3_reliability_skips_empty_bins_and_prints_the_stored_ece():
    fig = make_figures.fig3_reliability(_wm())
    ax = fig.axes[0]
    series = [ln for ln in ax.lines if ln.get_label().startswith("H = ")]
    assert [list(ln.get_xdata()) for ln in series] == [[0.85, 0.95], [0.85, 0.95]]
    assert [list(ln.get_ydata()) for ln in series] == [[0.8, 0.9], [0.8, 0.9]]
    assert "0.051" in ax.get_title() and "0.091" in ax.get_title()


def test_fig4_places_subset_scores_against_stored_latency():
    wm, vlm = _wm(), _vlm()
    fig = make_figures.fig4_wm_vs_vlm(wm, vlm)
    points = {c.get_label(): np.asarray(c.get_offsets()).tolist() for c in fig.axes[0].collections}
    assert points["VLM (zero-shot)"] == [[2345.0, 0.222]]
    wm4 = sorted(points["World model, H = 4"])
    np.testing.assert_allclose(wm4, sorted([[1.4, 0.45], [2.4, 0.55]]))
    texts = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "Qwen2.5-VL 7B (local)" in texts and "GPT-4o mini" not in texts and "gpt-4o-mini" not in texts


def _renderer(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def test_fig4_labels_stay_inside_the_axes_and_the_figure():
    fig = make_figures.fig4_wm_vs_vlm(_wm(), _vlm())
    ax = fig.axes[0]
    renderer = _renderer(fig)
    box = ax.get_window_extent(renderer)
    for t in ax.texts:
        tb = t.get_window_extent(renderer)
        assert box.x0 <= tb.x0 and tb.x1 <= box.x1, t.get_text()
    ylabel, figbox = ax.yaxis.label.get_window_extent(renderer), fig.bbox
    assert figbox.y0 <= ylabel.y0 and ylabel.y1 <= figbox.y1


def test_fig4_legend_covers_no_data_point():
    fig = make_figures.fig4_wm_vs_vlm(_wm(), _vlm())
    ax = fig.axes[0]
    legend_box = ax.get_legend().get_window_extent(_renderer(fig))
    for c in ax.collections:
        for x, y in ax.transData.transform(np.asarray(c.get_offsets())):
            assert not legend_box.contains(x, y), c.get_label()


def test_fig4_joins_each_arms_history_pair_with_a_neutral_line():
    fig = make_figures.fig4_wm_vs_vlm(_wm(), _vlm())
    pairs = [ln for ln in fig.axes[0].lines if ln.get_label() == "_history pair"]
    assert len(pairs) == len(ARMS)
    assert {ln.get_color() for ln in pairs} == {fig_style.AXIS}
    ends = sorted([list(zip(ln.get_xdata(), ln.get_ydata())) for ln in pairs])
    np.testing.assert_allclose(ends, [[(1.0, 0.41), (1.4, 0.45)], [(2.0, 0.51), (2.4, 0.55)]])  # A0, A3: H0 -> H4


def test_fig4_is_skipped_without_a_usable_vlm():
    vlm = _vlm()
    vlm["models"] = {"gpt-4o-mini": {"status": "skipped"}}
    assert make_figures.fig4_wm_vs_vlm(_wm(), vlm) is None


def test_safe_rl_bars_use_stored_means_and_cis_and_keep_unknown_variants():
    r = _rl()
    fig = make_figures.fig_safe_rl(r)
    ax = fig.axes[0]                                       # evaluation success
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["Unconstrained", "WM-Shield", "my_new_variant"]
    for bb, bars in zip(("ppo", "ddqn"), _bars(ax)):
        entries = [r["configs"][f"{bb}/{v}"]["eval"]["success_rate"] for v in ("unconstrained", "wm_shield",
                                                                              "my_new_variant")]
        assert [p.get_width() for p in bars.patches] == pytest.approx([e["mean"] for e in entries])
        np.testing.assert_allclose(_error_extents(bars, horizontal=True), [tuple(e["ci95"]) for e in entries])
    assert ax.get_xlim()[1] >= max(e["eval"]["success_rate"]["ci95"][1] for e in r["configs"].values())


def test_zero_and_missing_values_are_labelled_not_left_blank():
    r = _rl()
    del r["configs"]["ddqn/wm_shield"]["eval"]["success_rate"]
    fig = make_figures.fig_safe_rl(r)
    assert [t.get_text() for t in fig.axes[0].texts] == ["n/a"]
    assert [t.get_text() for t in fig.axes[1].texts] == ["0", "0"]   # unconstrained eval cost is 0 for both


def test_main_writes_only_figures_whose_inputs_exist(tmp_path):
    path = tmp_path / export_log.INPUTS["wm"]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_wm()))
    out = tmp_path / "figs"
    written = make_figures.main(["--root", str(tmp_path), "--out-dir", str(out)])
    assert sorted(written) == ["fig1_wm_arms", "fig2_history", "fig3_reliability"]
    for name in written:
        for ext in ("pdf", "png"):
            assert os.path.getsize(out / f"{name}.{ext}") > 0
        assert b"/Type3" not in (out / f"{name}.pdf").read_bytes()
    assert not (out / "fig5_blender_safe_rl.pdf").exists()


def test_figure_names_match_the_log_exporter():
    assert [name for name, _, _ in make_figures.FIGURE_SPECS] == list(export_log.FIGURES)


def test_learning_curves_are_the_stored_means_with_stored_ci_bands():
    r = _curves_rl()
    fig = make_figures.fig_learning_curves(r)
    assert len(fig.axes) == 4                              # rows: cost, success; columns: PPO, DDQN
    cost_ppo, success_ppo = fig.axes[0], fig.axes[2]
    for ax, metric in ((cost_ppo, "cum_cost"), (success_ppo, "success_rate_last50")):
        lines = {ln.get_label(): ln for ln in ax.lines}
        for v, label in (("unconstrained", "Unconstrained"), ("lagrangian", "Lagrangian"), ("wm_shield", "WM-Shield")):
            pts = r["curves"][f"ppo/{v}"]["at_fixed_episodes"]
            assert list(lines[label].get_xdata()) == [float(e) for e in CURVE_EPISODES]
            assert list(lines[label].get_ydata()) == pytest.approx([p[metric]["mean"] for p in pts])
        band_ys = {round(float(y), 6) for band in ax.collections for _, y in band.get_paths()[0].vertices}
        stored = {round(b, 6) for v in ("unconstrained", "lagrangian", "wm_shield")
                  for p in r["curves"][f"ppo/{v}"]["at_fixed_episodes"] for b in p[metric]["ci95"]}
        assert len(ax.collections) == 3 and band_ys == stored  # one band per coloured series, none for the oracle


def test_learning_curves_draw_the_oracle_as_a_neutral_dashed_reference():
    r = _curves_rl()
    ax = make_figures.fig_learning_curves(r).axes[0]
    ref = {ln.get_label(): ln for ln in ax.lines}["Oracle-Shield (reference)"]
    assert ref.get_color() == fig_style.INK_2 and ref.get_linestyle() == "--"
    assert list(ref.get_ydata()) == pytest.approx(
        [p["cum_cost"]["mean"] for p in r["curves"]["ppo/oracle_shield"]["at_fixed_episodes"]])


def test_learning_curves_name_lines_in_the_cost_row_only():
    fig = make_figures.fig_learning_curves(_curves_rl())
    names = {"Unconstrained", "Lagrangian", "WM-Shield", "Oracle-Shield"}
    assert {t.get_text() for t in fig.axes[0].texts} == names
    assert {t.get_text() for t in fig.axes[1].texts} == names
    assert len(fig.axes[2].texts) == 0 and len(fig.axes[3].texts) == 0


def test_lines_ending_closer_than_one_label_share_a_label_above_the_higher_line():
    fig, ax = plt.subplots()
    ax.set_ylim(0, 100)
    make_figures._end_labels(ax, [(10.0, 0.0, "Oracle-Shield"), (10.0, 1.0, "WM-Shield"), (10.0, 80.0, "Unconstrained")])
    placed = sorted((t.get_position()[1], t.get_text()) for t in ax.texts)
    lift = make_figures.END_LABEL_LIFT
    assert [name for _, name in placed] == ["WM-Shield, Oracle-Shield", "Unconstrained"]
    assert [y for y, _ in placed] == pytest.approx([0.01 + lift, 0.8 + lift])
    plt.close(fig)


def test_shared_labels_stay_at_least_one_gap_apart():
    fig, ax = plt.subplots()
    ax.set_ylim(0, 1)
    gap = make_figures.END_LABEL_GAP
    make_figures._end_labels(ax, [(1.0, 0.0, "a"), (1.0, 0.6 * gap, "b"), (1.0, 1.2 * gap, "c"), (1.0, 0.5, "d")])
    ys = sorted(t.get_position()[1] for t in ax.texts)
    assert len(ys) == 2 and ys[1] - ys[0] >= gap      # a, b and c chain into one label; d stands alone
    plt.close(fig)


def test_learning_curves_are_skipped_without_stored_curves():
    assert make_figures.fig_learning_curves({"configs": {}}) is None
    assert make_figures.fig_learning_curves({"curves": {"ppo/my_new_variant": {"at_fixed_episodes": []}}}) is None


def test_a_fourth_series_colour_is_refused():
    with pytest.raises(ValueError):
        fig_style.series_style(3)


def test_error_bars_come_from_stored_intervals():
    err = fig_style.yerr_from_ci([{"mean": 0.5, "ci95": [0.4, 0.7]}, None, {"mean": 0.2}])
    np.testing.assert_allclose(err, [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
