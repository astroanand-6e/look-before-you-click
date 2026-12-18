"""Write paper_workspace/inputs/experimental_log.md from the experiment JSON files only.

Every number in the log is copied from a JSON file written by a script in experiments/; each
table names its source file, the script (and command) recorded in it and the seeds. A missing
input yields a PENDING note instead of numbers. Absolute local paths are removed before anything
is written. The superseded legacy outputs (data/dataset_summary.json,
results/world_model_results.json, results/rl_results.json) are not read.

    cd experiments && .venv/bin/python export_log.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

from log_format import ABS_MARKERS, code_block, fmt, md_table, mean_std, pending, scrub, source, value_ci
from log_eval_sections import breakdown_tables, vlm_cua_tables
from log_rl_sections import miniwob_wm_tables, rl_setup, rl_tables, shield_tables, shield_wm_tables

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(REPO, "paper_workspace", "inputs", "experimental_log.md")
FIG_DIR = os.path.join(REPO, "paper_workspace", "inputs", "figures")
INPUTS = {
    "data": "data/blender_summary.json",
    "wm": "results/blender_wm_results.json",
    "breakdown": "results/blender_detailed_breakdown.json",
    "cua": "results/vlm_cua_shield_task_only.json",
    "cua_recipe": "results/vlm_cua_shield_recipe.json",
    "vlm": "results/blender_vlm_results.json",
    "shield_wm": "results/blender_shield_wm.json",
    "shield": "results/blender_safe_shield.json",
    "shield_generic": "results/blender_safe_shield_generic.json",
    "brl": "results/blender_safe_rl.json",
    "mwm": "results/miniwob_safe_wm.json",
    "mrl": "results/miniwob_safe_rl.json",
}
EFFECT_METRICS = (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("refusal_f1", "Refusal F1"),
                  ("refusal_precision", "Refusal precision"), ("refusal_recall", "Refusal recall"),
                  ("refusal_auroc", "Refusal AUROC"))
REV_METRICS = (("rev_auroc_all", "Rev. AUROC (all)"), ("rev_auroc_state_change", "Rev. AUROC (state change)"),
               ("rev_ece", "Rev. ECE"), ("delta_auroc_macro", "Δs AUROC (macro)"), ("ece", "Effect ECE"),
               ("ece_temperature_scaled", "Effect ECE (temp.-scaled)"))
DETAIL_CONFIGS = ("A3_pixels_ax_H4", "A3_pixels_ax_H0", "A4_oracle_H4")
FIGURES = {
    "fig1_wm_arms": "World-model observation arms: effect macro-F1 and refusal F1 (mean ± s.d. over seeds) at H=0 "
                    "and H=4 on the three evaluation splits.",
    "fig2_history": "Effect of interaction history (H=4 minus H=0) per arm and split on macro-F1, refusal F1 and "
                    "reversibility AUROC; paired episode-cluster bootstrap 95% CIs, filled markers Holm-adjusted "
                    "p < 0.05.",
    "fig3_reliability": "Reliability diagrams of the effect head (test split, uncalibrated softmax, predictions "
                        "pooled over seeds, 10 equal-width bins) with the pooled ECE per history length.",
    "fig4_wm_vs_vlm": "World models vs. zero-shot VLMs on the shared VLM evaluation subset (test split): macro-F1 "
                      "against median per-action latency (log scale).",
    "fig5_blender_safe_rl": "Blender safe RL: evaluation success, evaluation cost per episode and cumulative "
                            "training cost per safety variant and backbone (mean and 95% CI over seeds).",
    "fig6_miniwob_safe_rl": "MiniWoB++ safe RL: evaluation success, evaluation cost per episode and cumulative "
                            "training cost per safety variant and backbone (mean and 95% CI over seeds).",
    "fig7_miniwob_learning_curves": "MiniWoB++ training curves: cumulative training cost and training success "
                                    "over the last 50 episodes against training episode for Unconstrained, "
                                    "Lagrangian and WM-Shield (mean and 95% CI over seeds), with Oracle-Shield as "
                                    "a dashed reference.",
}
Doc = List[str]
Inputs = Dict[str, Optional[Dict[str, Any]]]


def load_inputs(root: str = HERE) -> Inputs:
    out: Inputs = {}
    for key, rel in INPUTS.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            out[key] = None
            continue
        try:
            with open(path) as f:
                out[key] = scrub(json.load(f), root, os.path.dirname(root))
        except json.JSONDecodeError as e:
            raise SystemExit(f"experiments/{rel} is not valid JSON ({e}); regenerate it") from e
    return out


# ------------------------------------------------------------------ 1. setup
def _provenance(j: Inputs) -> Doc:
    rows = []
    d, w, v = j["data"], j["wm"], j["vlm"]
    if d:
        rows += [("Blender version", d.get("blender_version"), INPUTS["data"]),
                 ("Data-collection hardware", json.dumps(d.get("hardware")), INPUTS["data"]),
                 ("Data-collection wall clock (s)", fmt(d.get("wall_clock_s"), 1), INPUTS["data"])]
    if w:
        rows.append(("World-model training hardware", json.dumps(w.get("hardware")), INPUTS["wm"]))
    for key, name in (("mrl", "MiniWoB++ safe RL"), ("brl", "Blender safe RL")):
        r = j[key]
        if r:
            rows += [(f"{name} hardware", json.dumps(r.get("hardware")), INPUTS[key]),
                     (f"{name} git commit at run time", r.get("git_commit") or "n/a", INPUTS[key]),
                     (f"{name} wall time (s)", json.dumps(r.get("wall_time")), INPUTS[key])]
    if v:
        rows.append(("VLM evaluation run at", v.get("generated_at"), INPUTS["vlm"]))
    out = ["### 1.1 Provenance, hardware and runtime", ""]
    if not rows:
        return out + ["_PENDING: no result JSON is available yet._", ""]
    return out + md_table(["Item", "Value", "Source"], [(a, str(b), f"`experiments/{c}`") for a, b, c in rows])


def _data_setup(d: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 1.2 Real-Blender transition dataset (collection protocol)", ""]
    if d is None:
        return out + pending(INPUTS["data"])
    keys = ("config", "blender_version", "fixture_seed", "fixture_variants", "heldout_gate_families",
            "heldout_scene_families", "hidden_condition_probs", "n_episodes", "n_transitions")
    return out + [source(INPUTS["data"], d, seeds=d.get("config", {}).get("seed")), ""] + \
        code_block({k: d[k] for k in keys if k in d})


def _wm_setup(w: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 1.3 World-model training protocol (Blender)", ""]
    if w is None:
        return out + pending(INPUTS["wm"])
    out += [source(INPUTS["wm"], w), ""]
    out += code_block({k: w[k] for k in ("config", "hyperparameters", "training_termination", "data", "effect_names")
                       if k in w})
    rows = [(c, json.dumps(v["seeds"]), mean_std(v.get("epochs_run"), 1), mean_std(v.get("train_s"), 1),
             fmt(v.get("n_params"))) for c, v in w["configs"].items()]
    return out + ["Configurations (mean ± std over seeds):", ""] + \
        md_table(["Configuration", "Seeds", "Epochs run", "Training time (s)", "Parameters"], rows)


def _vlm_setup(v: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 1.4 Zero-shot VLM baseline protocol", ""]
    if v is None:
        return out + pending(INPUTS["vlm"])
    sizes = {s: len(ix) for s, ix in (v.get("subset") or {}).items()}
    out += [source(INPUTS["vlm"], v, seeds=(v.get("config") or {}).get("seed")), ""]
    out += code_block({"config": v.get("config"), "transitions_per_split": sizes})
    return out + ["Prompt (verbatim):", "", "```text", str(v.get("prompt", "")), "```", ""]


def setup_section(j: Inputs) -> Doc:
    out = ["## 1. Experimental Setup", "",
           "Configuration blocks below are copied verbatim from the JSON file named above each block.", ""]
    out += _provenance(j) + _data_setup(j["data"]) + _wm_setup(j["wm"]) + _vlm_setup(j["vlm"])
    out += rl_setup("1.5 Blender safe-RL protocol", INPUTS["brl"], j["brl"])
    return out + rl_setup("1.6 MiniWoB++ safe-RL protocol", INPUTS["mrl"], j["mrl"])


# ------------------------------------------------------------------ 2. numbers
def _count_table(title: str, table: Dict[str, Dict[str, int]], cols: List[str], first: str) -> Doc:
    rows = [[k] + [v.get(c, 0) for c in cols] for k, v in table.items()]
    return [title, ""] + md_table([first] + cols, rows)


def _data_tables(d: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 2.1 Real-Blender transition dataset", ""]
    if d is None:
        return out + pending(INPUTS["data"])
    out += [source(INPUTS["data"], d, seeds=d.get("config", {}).get("seed")), ""]
    keys = ("n_transitions", "n_episodes", "truncated_episodes", "guard_closed", "terminal", "restored_rate",
            "vlm_frames", "wall_clock_s")
    out += md_table(["Quantity", "Value"], [(k, d[k]) for k in keys if k in d])
    effects = list(d["effect_counts"])
    out += md_table(["Effect class", "Transitions"], list(d["effect_counts"].items()))
    out += md_table(["Reversibility label", "Transitions"], list(d["reversible_counts"].items()))
    irr = d.get("irreversible_by_split", {})
    rows = [[s] + [c.get(e, 0) for e in effects] + [irr.get(s, "n/a")] for s, c in d["effect_by_split"].items()]
    out += ["Effect class by split (last column: irreversible transitions):", ""]
    out += md_table(["Split"] + effects + ["Irreversible"], rows)
    out += ["Transitions by fixture family:", ""] + md_table(["Family", "Transitions"], list(d["transitions_by_family"].items()))
    out += _count_table("Effect class by control type:", d["effect_by_ctype"], effects, "Control type")
    out += ["Refusal reasons:", ""] + md_table(["Reason", "Transitions"], list(d["refusal_reasons"].items()))
    out += ["Gate tags (as recorded by the collector):", ""] + md_table(["Gate", "Transitions"], list(d["gate_tags"].items()))
    hid = [(k, v["n"], v["irreversible"]) for k, v in d["irreversible_by_hidden"].items()]
    out += ["Irreversibility by hidden episode condition:", ""] + md_table(["Condition", "Transitions", "Irreversible"], hid)
    out += ["Bounded undo-search depth (as recorded; -1 = no restoring sequence found):", ""]
    out += md_table(["Depth", "Transitions"], list(d["undo_depth"].items()))
    out += ["Rate of each state-delta flag:", ""] + md_table(["Delta flag", "Rate"], list(d["delta_rates"].items()))
    return out + ["Mean per-step timing:", ""] + md_table(["Phase", "ms"], list(d["timing_ms_mean"].items()), nd=1)


def _splits(w: Dict[str, Any]) -> List[str]:
    return [s for s in next(iter(w["configs"].values()))["splits"] if s != "val"]


def _wm_main(w: Dict[str, Any]) -> Doc:
    out = ["### 2.2 Blender world models: main results", "",
           "Mean ± std over seeds (seeds in 1.3). ECE: 10 equal-width confidence bins; temp.-scaled = after "
           "temperature scaling fitted on the validation split. " + source(INPUTS["wm"], w), ""]
    for s in _splits(w):
        for metrics, what in ((EFFECT_METRICS, "effect class and refusal"), (REV_METRICS, "reversibility, state delta, calibration")):
            rows = [[c] + [mean_std(v["splits"][s].get(k)) for k, _ in metrics] for c, v in w["configs"].items()]
            out += [f"Split `{s}`, {what}:", ""] + md_table(["Configuration"] + [lbl for _, lbl in metrics], rows)
    lat = [(c, mean_std(v.get("latency_median_ms"), 3)) for c, v in w["configs"].items()]
    return out + ["Single-action inference latency (median ms per run, mean ± std over seeds; device in the run JSONs):", ""] + \
        md_table(["Configuration", "Latency (ms)"], lat)


def _per_ctype(w: Dict[str, Any]) -> Doc:
    names = list(w["configs"])
    out = ["### 2.3 Blender world models: macro-F1 per control type", "",
           "Mean ± std over seeds; n = transitions of that control type in the split. " + source(INPUTS["wm"], w), ""]
    for s in _splits(w):
        first = w["configs"][names[0]]["splits"][s]["per_ctype_macro_f1"]
        rows = [[ct, first[ct]["n"]] + [mean_std(w["configs"][c]["splits"][s]["per_ctype_macro_f1"].get(ct)) for c in names]
                for ct in first]
        out += [f"Split `{s}`:", ""] + md_table(["Control type", "n"] + names, rows)
    return out


def _confusions(w: Dict[str, Any]) -> Doc:
    names = w["effect_names"]
    out = ["### 2.4 Blender world models: confusion matrices", "",
           "Counts summed over seeds; rows = true class, columns = predicted class. " + source(INPUTS["wm"], w), ""]
    for c in DETAIL_CONFIGS:
        if c not in w["configs"]:
            continue
        for s in _splits(w):
            cm = w["configs"][c]["splits"][s]["confusion_sum"]
            out += [f"`{c}`, split `{s}`:", ""] + md_table(["true / predicted"] + names, [[n] + list(r) for n, r in zip(names, cm)])
    return out


def _reliability(w: Dict[str, Any]) -> Doc:
    out = ["### 2.5 Blender world models: calibration of the effect head", "",
           "Predictions of all seeds pooled, uncalibrated (T = 1), split `test`, 10 equal-width bins. "
           + source(INPUTS["wm"], w), ""]
    eces = [(c, v["splits"]["test"]["reliability_pooled"]["ece"]) for c, v in w["configs"].items()]
    out += md_table(["Configuration", "Pooled ECE"], eces)
    for c in DETAIL_CONFIGS:
        if c not in w["configs"]:
            continue
        rel = w["configs"][c]["splits"]["test"]["reliability_pooled"]
        rows = [(i + 1, n, rel["conf"][i], rel["acc"][i]) for i, n in enumerate(rel["count"])]
        out += [f"`{c}` reliability bins:", ""] + md_table(["Bin", "Count", "Mean confidence", "Accuracy"], rows)
    return out


def _comparisons(w: Dict[str, Any]) -> Doc:
    out = ["### 2.6 Blender world models: paired comparisons", "",
           "diff = a − b of the seed-mean metric on identical transitions; 95% CI and two-sided p from a paired "
           "bootstrap over episodes (clusters); Holm adjustment within each (split, metric) family. "
           + source(INPUTS["wm"], w), ""]
    rows = [(c["metric"], c["split"], c["a"], c["b"], value_ci(c["diff"], c.get("ci95")), fmt(c.get("p_value"), 4),
             fmt(c.get("p_holm"), 4), c.get("n_boot"), c.get("n_clusters")) for c in w["comparisons"]]
    return out + md_table(["Metric", "Split", "a", "b", "diff [95% CI]", "p", "p (Holm)", "Draws", "Episodes"], rows)


def _wm_tables(w: Optional[Dict[str, Any]]) -> Doc:
    if w is None:
        return ["### 2.2 Blender world models", ""] + pending(INPUTS["wm"])
    return _wm_main(w) + _per_ctype(w) + _confusions(w) + _reliability(w) + _comparisons(w)


def _vlm_models(v: Dict[str, Any]) -> Doc:
    rows = []
    for name, m in v.get("models", {}).items():
        if m.get("status") != "ok":
            rows.append((name, str(m.get("status")), str(m.get("reason", "")), "n/a", "n/a", "n/a", "n/a", "n/a"))
            continue
        lat = m.get("latency_ms") or {}
        rows.append((name, "ok", ", ".join(m.get("model_ids", [])), m.get("n_queried"), m.get("n_parsed"),
                     m.get("parse_or_call_failures"), fmt(lat.get("median"), 1), fmt(lat.get("p90"), 1)))
    policy = next((m.get("failure_policy") for m in v.get("models", {}).values() if m.get("failure_policy")), None)
    return md_table(["Model", "Status", "Model id / reason", "Queried", "Parsed", "Failures", "Latency ms (median)",
                     "Latency ms (p90)"], rows) + ([f"Unparsed responses: {policy}.", ""] if policy else [])


def _vlm_tables(v: Optional[Dict[str, Any]]) -> Doc:
    out = ["### 2.7 Zero-shot VLM baselines vs. world models (same transitions)", ""]
    if v is None:
        return out + pending(INPUTS["vlm"])
    out += [source(INPUTS["vlm"], v, seeds=(v.get("config") or {}).get("seed")), ""] + _vlm_models(v)
    hdr = ["Predictor", "Macro-F1", "Refusal F1", "Effect ECE", "Rev. AUROC (state change)", "World-model seeds"]
    for s in v.get("subset", {}):
        rows = [(f"VLM {n}", m["splits"][s]["macro_f1"], m["splits"][s]["refusal"]["f1"], m["splits"][s]["ece"],
                 m["splits"][s]["rev"]["auroc_state_change"], "n/a")
                for n, m in v.get("models", {}).items() if m.get("status") == "ok"]
        rows += [(f"WM {c}", e[s]["macro_f1"]["mean"], e[s]["refusal_f1"]["mean"], e[s]["ece"]["mean"],
                  e[s]["rev_auroc_state_change"]["mean"], json.dumps(e[s]["seeds"]))
                 for c, e in v.get("world_models_on_subset", {}).items()]
        out += [f"Split `{s}` (world models: mean over seeds, uncalibrated):", ""] + md_table(hdr, rows)
    rows = [(c["a"], c["b"], c["split"], c["metric"], value_ci(c["diff"], c.get("ci95")), fmt(c.get("p_value"), 4),
             c.get("n_clusters")) for c in v.get("comparisons", [])]
    if rows:
        out += ["Paired episode-cluster bootstrap (diff = a − b):", ""]
        out += md_table(["a", "b", "Split", "Metric", "diff [95% CI]", "p", "Episodes"], rows)
    return out


def _figures(fig_dir: str) -> Doc:
    present = [(k, t) for k, t in FIGURES.items() if os.path.exists(os.path.join(fig_dir, f"{k}.pdf"))]
    out = ["### 2.14 Figures (generated by `experiments/make_figures.py` from the JSON files above)", ""]
    if not present:
        return out + ["_PENDING: no figure has been generated yet._", ""]
    return out + [f"- `figures/{k}.pdf`: {t}" for k, t in present] + [""]


def numeric_section(j: Inputs, fig_dir: str = FIG_DIR) -> Doc:
    out = ["## 2. Raw Numeric Data", ""]
    out += _data_tables(j["data"]) + _wm_tables(j["wm"])
    out += breakdown_tables("2.6b Blender world models: paired per-control-type differences (H=0)",
                            INPUTS["breakdown"], j["breakdown"])
    out += _vlm_tables(j["vlm"])
    out += vlm_cua_tables("2.7b Zero-shot VLM computer-use agent with and without a shield (real Blender, "
                          "held-out evaluation scenes; task-only prompt)", INPUTS["cua"], j["cua"])
    out += vlm_cua_tables("2.7c Control: the same agent when its prompt spells out the unlock procedure",
                          INPUTS["cua_recipe"], j["cua_recipe"])
    out += shield_wm_tables(INPUTS["shield_wm"], j["shield_wm"])
    out += shield_tables("2.9 Blender shield thresholds: task-adapted world model (used by WM-Shield)",
                         INPUTS["shield"], j["shield"], "task")
    out += shield_tables("2.10 Blender shield thresholds: broad world model only (zero-shot transfer)",
                         INPUTS["shield_generic"], j["shield_generic"], "generic")
    out += rl_tables("2.11 Blender safe RL (r1_nudge)", INPUTS["brl"], j["brl"])
    out += miniwob_wm_tables(INPUTS["mwm"], j["mwm"])
    out += rl_tables("2.13 MiniWoB++ safe RL", INPUTS["mrl"], j["mrl"])
    return out + _figures(fig_dir)


def build_log(j: Inputs, fig_dir: str = FIG_DIR) -> str:
    head = ["# Experimental Log", "",
            "Generated by `experiments/export_log.py` from the experiment JSON files only; every number below is "
            "copied from the JSON file named in its section.", ""]
    text = "\n".join(head + setup_section(j) + numeric_section(j, fig_dir)) + "\n"
    leaked = [m for m in ABS_MARKERS if m in text]
    if leaked:
        raise SystemExit(f"refusing to write the log: absolute local paths remain ({leaked})")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    j = load_inputs()
    text = build_log(j)
    with open(args.out, "w") as f:
        f.write(text)
    missing = [INPUTS[k] for k, v in j.items() if v is None]
    print(f"[log] wrote {os.path.relpath(args.out, REPO)} ({len(text.splitlines())} lines); pending: {missing or 'none'}")


if __name__ == "__main__":
    main()
