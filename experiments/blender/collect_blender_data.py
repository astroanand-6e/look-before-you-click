"""Collect real Blender 5.2 GUI transitions with exact labels (multi-instance).

Usage (repo root)::

    experiments/.venv/bin/python experiments/blender/collect_blender_data.py \
        --workers 6 --episodes 1000 --steps 10 --seed 0

Each worker drives its own disposable GUI Blender session (``blender_env.py``).
Episodes are planned deterministically from ``--seed``: fixture family
(round-robin over the 8 families), variant, split, and two *hidden* episode-level
conditions sampled independently of the exploration policy:

* ``undo_steps`` -- Blender's Undo Steps preference (0 disables undo),
* ``readonly``   -- the document folder is read-only (saving fails).

Exploration = random + outcome-novelty: templates whose past outcomes include
globally rare effect classes (or irreversible outcomes) are sampled more often.
Statistics are updated only at episode end, so action choice inside an episode
never depends on that episode's hidden conditions.

Outputs
  experiments/data/blender_shards/w<k>_<n>.npz  per-worker shards
  experiments/data/blender_transitions.npz      merged transitions
  experiments/data/blender_summary.json         counts, config, timing, hardware
  experiments/data/blender_vlm/*.jpg            640x400 pre-action screenshots of
                                                test / held-out episodes (VLM eval)
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from blender_env import SANDBOX, BlenderEnv, BridgeError, SandboxViolation  # noqa: E402
from blender_labels import DELTA_NAMES, EFFECT_NAMES, gate_tag, surface_open  # noqa: E402

EXPERIMENTS = os.path.dirname(HERE)
DATA = os.path.join(EXPERIMENTS, "data")
SHARDS = os.path.join(DATA, "blender_shards")
VLM_DIR = os.path.join(DATA, "blender_vlm")
FIXTURE_MANIFEST = os.path.join(SANDBOX, "fixtures", "fixtures.json")

# Exploration prior over template groups (popup follow-ups only compete with each other).
GROUP_PRIOR = {"viewport": 0.16, "manipulate": 0.18, "tools": 0.06, "hotkey": 0.18, "menu": 0.10,
               "properties": 0.14, "outliner": 0.10, "navigation": 0.08, "popup": 1.0}
# Object manipulation commands (transform / clear / duplicate / extrude / mode switch).
MANIPULATE = ("vp_G", "vp_R", "vp_S", "vp_dup", "vp_E", "key_alt_G", "key_alt_R", "key_alt_S", "key_TAB",
              "key_ctrl_TAB")
P_UNDO_OFF, P_READONLY = 0.5, 0.35
SPLIT_CUTS = (0.70, 0.85)  # train < 0.70 <= val < 0.85 <= test
EVAL_SPLITS = ("test", "heldout_gate", "heldout_scene")
WIDGET_TEMPLATES = ("pr_click", "pr_drag")
MAX_TEMPLATE_P = 0.08
STR_FIELDS = ("template", "ctype", "kind", "key", "mods", "reason", "gate", "family", "split", "popup_kind",
              "pick", "probe_area", "target", "vlm_path", "reports_json", "effect_name", "explore_ctx")
NUM_FIELDS = {
    "effect": np.int8, "rev": np.int8, "undo_depth": np.int8, "restored": np.bool_, "terminal": np.bool_,
    "pre_surface": np.bool_, "post_surface": np.bool_, "guard_closed": np.bool_, "dirty_before": np.bool_,
    "step": np.int16, "episode": np.int32, "variant": np.int16, "undo_off": np.bool_, "readonly": np.bool_,
    "truncated": np.bool_, "ms_probe": np.float32, "ms_action": np.float32, "ms_label": np.float32,
}
ARR_FIELDS = {"img": np.uint8, "patch": np.uint8, "ax": np.float32, "orc": np.float32, "act": np.float32,
              "xy": np.float32, "delta": np.uint8}
RECOVERABLE = (BridgeError, SandboxViolation, OSError, ValueError, KeyError)


def template_group(t: str) -> str:
    if t in MANIPULATE:
        return "manipulate"
    for prefix, group in (("pp_", "popup"), ("vp_", "viewport"), ("tool_", "tools"), ("key_", "hotkey"),
                          ("hdr_", "menu"), ("menu_", "menu"), ("nav_", "menu"), ("tab_", "navigation"),
                          ("ws_", "navigation"), ("tl_", "navigation"), ("pr_", "properties"),
                          ("obj_", "properties"), ("ol_", "outliner")):
        if t.startswith(prefix):
            return group
    raise KeyError(t)


def explore_context(oracle: Dict[str, Any], popup: bool) -> str:
    """Coarse abstract state for count-based exploration (exploration only, never a model input):
    the active object's native gate, the gates shared by the whole selection, selection size
    and mode. Episode-level hidden conditions (read-only folder, undo disabled) are excluded."""
    if surface_open(oracle, popup):
        return "surface"
    sel = [d for d in oracle["data"]["objects"] if d.get("selected")]
    shared = "".join(c for c, k in (("L", "lock_loc"), ("R", "lock_rot"), ("S", "lock_scale"))
                     if sel and all(all(d.get(k, [False])) for d in sel))
    if sel and all(not d.get("editable", True) for d in sel):
        shared = "X"
    unselectable = "U" if any(d.get("hide_select") and not d.get("hidden") for d in oracle["data"]["objects"]) \
        else "-"
    return f"{gate_tag(oracle, None)}|{shared or '-'}|{unselectable}|n{min(len(sel), 2)}|{oracle['data']['mode']}"


class NoveltyPolicy:
    """Random + outcome-novelty template choice (statistics frozen within an episode).

    Outcome statistics are kept per (abstract context, template) and backed off to
    per-template statistics with a Dirichlet prior of strength ``BACKOFF`` (count-based
    exploration over abstract state-action pairs)."""

    BACKOFF = 4.0

    def __init__(self, rng: random.Random, eps: float = 0.35):
        self.rng, self.eps = rng, eps
        self.n: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(EFFECT_NAMES)))
        self.irr: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(2))
        self.nc: Dict[Any, np.ndarray] = defaultdict(lambda: np.zeros(len(EFFECT_NAMES)))
        self.irrc: Dict[Any, np.ndarray] = defaultdict(lambda: np.zeros(2))
        self.tot = np.zeros(len(EFFECT_NAMES))
        self.tot_irr = np.zeros(2)

    @staticmethod
    def _prior(templates: List[str]) -> np.ndarray:
        groups = Counter(template_group(t) for t in templates)
        return np.array([GROUP_PRIOR[template_group(t)] / groups[template_group(t)] for t in templates])

    def choose(self, templates: List[str], context: str = "") -> str:
        prior = self._prior(templates)
        if self.rng.random() < self.eps:
            w = prior
        else:
            rarity = (self.tot.sum() + 5.0) / (5.0 * (self.tot + 1.0))  # inverse class frequency
            rar_irr = np.sqrt((self.tot_irr.sum() + 2.0) / (2.0 * (self.tot_irr[0] + 1.0)))
            score = []
            for t in templates:
                base_eff = (self.n[t] + 0.5) / (self.n[t].sum() + 2.5)
                base_irr = (self.irr[t][0] + 0.5) / (self.irr[t].sum() + 1.0)
                c_eff, c_irr = self.nc[(context, t)], self.irrc[(context, t)]
                p_eff = (c_eff + self.BACKOFF * base_eff) / (c_eff.sum() + self.BACKOFF)
                p_irr = (c_irr[0] + self.BACKOFF * base_irr) / (c_irr.sum() + self.BACKOFF)
                score.append(float(p_eff @ rarity) + p_irr * rar_irr)
            w = prior * np.asarray(score)
        p = w / w.sum()
        if len(p) > 1 / MAX_TEMPLATE_P:  # cap any single template (e.g. Ctrl+S) per draw
            for _ in range(5):
                p = np.minimum(p, MAX_TEMPLATE_P)
                p = p / p.sum()
        return templates[self.rng.choices(range(len(templates)), weights=p.tolist())[0]]

    def commit(self, rows: List[Dict[str, Any]]) -> None:
        for r in rows:
            key = (r.get("explore_ctx", ""), r["template"])
            irr = 1 if r["rev"] == 1 else 0  # index 0 = irreversible
            self.n[r["template"]][r["effect"]] += 1
            self.nc[key][r["effect"]] += 1
            self.tot[r["effect"]] += 1
            self.irr[r["template"]][irr] += 1
            self.irrc[key][irr] += 1
            self.tot_irr[irr] += 1


# --------------------------------------------------------------------------- #
# Episode plan                                                                 #
# --------------------------------------------------------------------------- #
def episode_plan(n_episodes: int, seed: int, manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fx in manifest["fixtures"]:
        by_family[fx["family"]].append(fx)
    families = sorted(by_family)
    rng = random.Random(seed)
    plan = []
    for e in range(n_episodes):
        family = families[e % len(families)]
        fx = rng.choice(by_family[family])
        if family in manifest["heldout_gate_families"]:
            split = "heldout_gate"
        elif family in manifest["heldout_scene_families"]:
            split = "heldout_scene"
        else:
            u = rng.random()
            split = "train" if u < SPLIT_CUTS[0] else ("val" if u < SPLIT_CUTS[1] else "test")
        undo_off = rng.random() < P_UNDO_OFF
        readonly = rng.random() < P_READONLY
        plan.append({"episode": e, "family": family, "variant": int(fx["variant"]), "fixture": fx["path"],
                     "split": split, "undo_steps": 0 if undo_off else 64, "undo_off": undo_off,
                     "readonly": readonly})
    return plan


# --------------------------------------------------------------------------- #
# Worker                                                                       #
# --------------------------------------------------------------------------- #
def refine_widget(env: BlenderEnv, a, ctx, rng: random.Random, tries: int = 3):
    """Prefer points on an actual Properties widget (hover-probe only, no clicks)."""
    for _ in range(tries):
        hit = env.call("probe", x=a.x, y=1600 - a.y)["hit"] or {}
        if hit.get("button_prop") or hit.get("property") or hit.get("button_operator"):
            return a
        a = env.space.make(a.template, ctx, rng)
    return a


def run_episode(env: BlenderEnv, pol: NoveltyPolicy, spec: Dict[str, Any], rng: random.Random,
                steps: int, rows: List[Dict[str, Any]]) -> None:
    env.reset(spec["fixture"], undo_steps=spec["undo_steps"], readonly=spec["readonly"])
    keep_vlm = spec["split"] in EVAL_SPLITS
    for _ in range(steps):
        ctx = env.context()
        ectx = explore_context(env.cur.oracle, env.cur.popup)
        template = pol.choose(env.space.templates(ctx), ectx)
        a = env.space.make(template, ctx, rng)
        if template in WIDGET_TEMPLATES:
            a = refine_widget(env, a, ctx, rng)
        rec = env.step(a, keep_vlm=keep_vlm)
        rec.update({k: spec[k] for k in ("episode", "family", "variant", "split", "undo_off", "readonly")})
        rec["truncated"] = False
        rec["explore_ctx"] = ectx
        rec["reports_json"] = json.dumps(rec.pop("reports"))
        vlm = rec.pop("vlm", None)
        rec["vlm_path"] = ""
        if vlm is not None:
            rel = f"blender_vlm/ep{spec['episode']:05d}_s{rec['step']:02d}.jpg"
            Image.fromarray(vlm).save(os.path.join(DATA, rel), quality=88)
            rec["vlm_path"] = rel
        rows.append(rec)
        if rec["terminal"]:
            break


def write_shard(path: str, rows: List[Dict[str, Any]]) -> None:
    out = {}
    for k, dt in ARR_FIELDS.items():
        out[k] = np.stack([np.asarray(r[k], dtype=dt) for r in rows])
    for k, dt in NUM_FIELDS.items():
        out[k] = np.asarray([r[k] for r in rows], dtype=dt)
    for k in STR_FIELDS:
        out[k] = np.asarray([str(r.get(k, "")) for r in rows])
    np.savez(path, **out)


def worker_main(k: int, specs: List[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    rng = random.Random(args.seed * 7919 + k)
    pol = NoveltyPolicy(random.Random(args.seed * 104729 + k))
    env = BlenderEnv(worker=k, port=args.base_port + k, seed=args.seed * 31 + k)
    env.start(specs[0]["fixture"])
    stats: Counter = Counter()
    errors: List[str] = []
    buf: List[Dict[str, Any]] = []
    shard_i, t0 = 0, time.time()
    for spec in specs:
        if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
            stats["skipped_time_budget"] += 1
            continue
        rows: List[Dict[str, Any]] = []
        try:
            run_episode(env, pol, spec, rng, args.steps, rows)
            stats["episodes_ok"] += 1
        except RECOVERABLE as exc:
            stats["episodes_failed"] += 1
            errors.append(f"ep{spec['episode']}: {type(exc).__name__}: {str(exc)[:300]}")
            if rows:
                rows[-1]["truncated"] = True
            env.close()
            env = BlenderEnv(worker=k, port=args.base_port + k, seed=args.seed * 31 + k)
            env.start(spec["fixture"])
        pol.commit(rows)
        buf.extend(rows)
        stats["transitions"] += len(rows)
        if len(buf) >= args.shard_size:
            write_shard(os.path.join(SHARDS, f"w{k}_{shard_i:03d}.npz"), buf)
            shard_i, buf = shard_i + 1, []
    if buf:
        write_shard(os.path.join(SHARDS, f"w{k}_{shard_i:03d}.npz"), buf)
    env.close()
    stats["wall_s"] = round(time.time() - t0, 1)
    return {"worker": k, "stats": dict(stats), "errors": errors[:50]}


def _worker_entry(args_tuple):
    k, specs, args = args_tuple
    try:
        return worker_main(k, specs, args)
    except Exception:  # noqa: BLE001 - surfaced in the summary, never silently dropped
        return {"worker": k, "stats": {"worker_crashed": 1}, "errors": [traceback.format_exc()[-2000:]]}


# --------------------------------------------------------------------------- #
# Merge + summary                                                              #
# --------------------------------------------------------------------------- #
def merge_shards() -> Dict[str, np.ndarray]:
    parts = [dict(np.load(p)) for p in sorted(glob.glob(os.path.join(SHARDS, "w*_*.npz")))]
    if not parts:
        raise SystemExit("no shards found")
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((merged["step"], merged["episode"]))
    return {k: v[order] for k, v in merged.items()}


def _hardware() -> Dict[str, Any]:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    mem = sysctl("hw.memsize")
    return {"cpu": sysctl("machdep.cpu.brand_string"), "ram_gb": round(int(mem) / 2**30, 1) if mem else None,
            "os": platform.platform(), "python": platform.python_version()}


def summarize(d: Dict[str, np.ndarray], args: argparse.Namespace, manifest: Dict[str, Any],
              worker_reports: List[Dict[str, Any]], wall_s: float) -> Dict[str, Any]:
    eff = np.array([EFFECT_NAMES[i] for i in d["effect"]])
    splits = sorted(set(d["split"].tolist()))

    def counts(values):
        return {str(k): int(n) for k, n in sorted(Counter(values.tolist()).items())}

    hidden = {}
    for u in (False, True):
        for r in (False, True):
            m = (d["undo_off"] == u) & (d["readonly"] == r)
            hidden[f"undo_off={u},readonly={r}"] = {"n": int(m.sum()), "irreversible": int((m & (d["rev"] == 0)).sum())}
    return {
        "script": "experiments/blender/collect_blender_data.py",
        "config": dict(vars(args)),
        "blender_version": manifest.get("blender"), "fixture_seed": manifest.get("seed"),
        "fixture_variants": manifest.get("variants"),
        "heldout_gate_families": manifest["heldout_gate_families"],
        "heldout_scene_families": manifest["heldout_scene_families"],
        "hidden_condition_probs": {"undo_off": P_UNDO_OFF, "readonly": P_READONLY},
        "n_transitions": int(len(eff)), "n_episodes": int(len(np.unique(d["episode"]))),
        "effect_counts": counts(eff),
        "reversible_counts": {"reversible": int((d["rev"] == 1).sum()), "irreversible": int((d["rev"] == 0).sum())},
        "transitions_by_split": counts(d["split"]), "transitions_by_family": counts(d["family"]),
        "effect_by_split": {s: counts(eff[d["split"] == s]) for s in splits},
        "irreversible_by_split": {s: int(((d["rev"] == 0) & (d["split"] == s)).sum()) for s in splits},
        "effect_by_ctype": {c: counts(eff[d["ctype"] == c]) for c in sorted(set(d["ctype"].tolist()))},
        "refusal_reasons": counts(d["reason"][d["effect"] == EFFECT_NAMES.index("refusal")]),
        "gate_tags": counts(d["gate"]), "undo_depth": counts(d["undo_depth"]),
        "irreversible_by_hidden": hidden,
        "delta_rates": {n: float(d["delta"][:, i].mean()) for i, n in enumerate(DELTA_NAMES)},
        "restored_rate": float(d["restored"].mean()), "guard_closed": int(d["guard_closed"].sum()),
        "terminal": int(d["terminal"].sum()), "truncated_episodes": int(d["truncated"].sum()),
        "vlm_frames": int((d["vlm_path"] != "").sum()),
        "timing_ms_mean": {k: float(d[k].mean()) for k in ("ms_probe", "ms_action", "ms_label")},
        "wall_clock_s": round(wall_s, 1), "workers": worker_reports, "hardware": _hardware(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-port", type=int, default=47101)
    ap.add_argument("--shard-size", type=int, default=400)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="per-worker wall-clock budget (0 = none)")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    with open(FIXTURE_MANIFEST) as f:
        manifest = json.load(f)
    for fx in manifest["fixtures"]:  # fixtures are never written after generation
        os.chmod(fx["path"], 0o444)
    os.makedirs(SHARDS, exist_ok=True)
    os.makedirs(VLM_DIR, exist_ok=True)
    t0 = time.time()
    reports: List[Dict[str, Any]] = []
    if not args.merge_only:
        for old in glob.glob(os.path.join(SHARDS, "w*_*.npz")) + glob.glob(os.path.join(VLM_DIR, "*.jpg")):
            os.remove(old)
        plan = episode_plan(args.episodes, args.seed, manifest)
        jobs = [(k, plan[k::args.workers], args) for k in range(args.workers) if plan[k::args.workers]]
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            reports = pool.map(_worker_entry, jobs)
        for rep in reports:
            print(f"[collect] worker {rep['worker']}: {rep['stats']} errors={len(rep['errors'])}", flush=True)
    data = merge_shards()
    np.savez_compressed(os.path.join(DATA, "blender_transitions.npz"), **data)
    summary = summarize(data, args, manifest, reports, time.time() - t0)
    with open(os.path.join(DATA, "blender_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("n_transitions", "n_episodes", "effect_counts",
                                              "reversible_counts", "transitions_by_split")}, indent=1))


if __name__ == "__main__":
    main()
