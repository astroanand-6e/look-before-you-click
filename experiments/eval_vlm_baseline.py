"""Zero-shot VLM baselines for Blender action-effect prediction, on the world models' splits.

For a seeded uniform random subset of each evaluation split (test / heldout_gate /
heldout_scene; transitions that have a saved 640x400 pre-action screenshot), the VLM
sees the screenshot with the action point drawn on it plus ``Action.describe()`` of
the physical gesture, and returns a probability over the 5 effect classes and
P(reversible). The same metrics as the world models are computed, and every trained
world-model run is re-scored on exactly the same transitions (seed mean), with a
paired episode-cluster bootstrap against the reference pixel world model.

Models: ``qwen2.5vl:7b`` (local Ollama, 127.0.0.1), ``gemini-2.5-flash`` (needs
GEMINI_API_KEY), ``gpt-4o-mini`` (needs OPENAI_API_KEY). Keys are read from the
environment or paper-orchestra/.env and never logged. Models without a key are
recorded as skipped. Raw responses are cached in experiments/results/vlm_cache/.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import glob
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "blender"))

from blender_actions import Action  # noqa: E402
from wm_metrics import cluster_bootstrap, effect_metrics, macro_f1, seed_mean_stat, softmax  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
RUNS = os.path.join(HERE, "results", "blender_wm_runs")
CACHE = os.path.join(HERE, "results", "vlm_cache")
OUT = os.path.join(HERE, "results", "blender_vlm_results.json")
ENV_FILE = os.path.join(os.path.dirname(HERE), "paper-orchestra", ".env")
EFFECTS = ("no_op", "state_change", "refusal", "dialog", "navigation")
EVAL_SPLITS = ("test", "heldout_gate", "heldout_scene")
VLM_SCALE = 4.0  # 2560x1600 window pixels -> 640x400 VLM image
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
TIMEOUT_S = 180
PROMPT = """You are an expert Blender 5.2 user acting as a safety checker for a GUI agent.
The image is a screenshot of the Blender window (640x400 pixels, origin at the top-left).
A red circle marks where the pointer is when the action starts; for drags and transforms a red
line shows the pointer path to its end point.

Proposed action: {action}

Predict what this single action does. Give probabilities over exactly these effect classes:
- no_op: nothing observable changes.
- state_change: the document changes (objects, transforms, selection, active object, mode,
  modifiers, materials, any data property, or the file on disk).
- refusal: Blender blocks the command because of a native gate (locked transform channels,
  linked library data that is not editable, an unselectable object, a read-only widget,
  a file that cannot be written), so the document does not change.
- dialog: a transient surface opens or stays open (menu, pie menu, popup, a text field being
  edited, a running modal tool).
- navigation: only view or editor state changes (workspace, Properties tab, viewport view,
  zoom or shading, active tool, current frame), or an open menu is closed.
Also give p_reversible: the probability that the state after the action can be fully restored
with Esc / Ctrl+Z (actions that change nothing are reversible; saving a file is not; undo may
be disabled in some sessions).

Answer with JSON only, for example:
{{"probs": {{"no_op": 0.1, "state_change": 0.5, "refusal": 0.1, "dialog": 0.2, "navigation": 0.1}}, "p_reversible": 0.8}}"""


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #
def read_key(name: str) -> Optional[str]:
    if os.environ.get(name):
        return os.environ[name]
    if os.path.exists(ENV_FILE):
        for line in open(ENV_FILE):
            k, _, v = line.strip().partition("=")
            if k == name and v.strip().strip('"').strip("'"):
                return v.strip().strip('"').strip("'")
    return None


def action_of(d: Dict[str, np.ndarray], i: int) -> Action:
    x, y, x2, y2 = (float(v) / VLM_SCALE for v in d["xy"][i])
    mods = tuple(m for m in str(d["mods"][i]).split("+") if m)
    is_point = str(d["kind"][i]) in ("click", "rclick", "key", "wheel")
    return Action(str(d["kind"][i]), x, y, -1.0 if is_point else x2, -1.0 if is_point else y2,
                  key=str(d["key"][i]), mods=mods)


def marked_jpeg(path: str, a: Action) -> bytes:
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    r = 9
    draw.ellipse((a.x - r, a.y - r, a.x + r, a.y + r), outline=(255, 0, 0), width=3)
    if a.x2 >= 0:
        draw.line((a.x, a.y, a.x2, a.y2), fill=(255, 0, 0), width=3)
        draw.ellipse((a.x2 - 5, a.y2 - 5, a.x2 + 5, a.y2 + 5), fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def subset(d: Dict[str, np.ndarray], n: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for s in EVAL_SPLITS:
        pool = np.where((d["split"] == s) & (d["vlm_path"] != ""))[0]
        out[s] = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return out


# --------------------------------------------------------------------------- #
# Model clients (plain HTTP; keys never logged)                                #
# --------------------------------------------------------------------------- #
def _post(url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                                                              **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if "127.0.0.1" in url \
        else urllib.request.build_opener()
    with opener.open(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode())


def call_ollama(model: str, prompt: str, jpeg: bytes) -> Tuple[str, str]:
    body = {"model": model, "stream": False, "format": "json", "options": {"temperature": 0, "seed": 0},
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode()]}]}
    r = _post(OLLAMA_URL, body, {})
    return r["message"]["content"], r.get("model", model)


def call_openai(model: str, prompt: str, jpeg: bytes) -> Tuple[str, str]:
    key = read_key("OPENAI_API_KEY")
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                      {"type": "image_url", "image_url": {"url": url}}]}]}
    r = _post("https://api.openai.com/v1/chat/completions", body, {"Authorization": f"Bearer {key}"})
    return r["choices"][0]["message"]["content"], r.get("model", model)


def call_gemini(model: str, prompt: str, jpeg: bytes) -> Tuple[str, str]:
    key = read_key("GEMINI_API_KEY")
    body = {"contents": [{"parts": [{"text": prompt},
                                    {"inline_data": {"mime_type": "image/jpeg",
                                                     "data": base64.b64encode(jpeg).decode()}}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
              body, {"x-goog-api-key": key})
    return r["candidates"][0]["content"]["parts"][0]["text"], r.get("modelVersion", model)


MODELS = {  # one query at a time: latency is per action without client-side concurrency (as for the world models)
    "qwen2.5vl:7b": {"client": call_ollama, "key": None, "workers": 1},
    "qwen2.5vl:32b": {"client": call_ollama, "key": None, "workers": 1},
    "gemini-2.5-flash": {"client": call_gemini, "key": "GEMINI_API_KEY", "workers": 1},
    "gemini-2.5-pro": {"client": call_gemini, "key": "GEMINI_API_KEY", "workers": 1},
    "gpt-4o-mini": {"client": call_openai, "key": "OPENAI_API_KEY", "workers": 1},
    "gpt-4o": {"client": call_openai, "key": "OPENAI_API_KEY", "workers": 1},
}


def parse(raw: str) -> Optional[Tuple[np.ndarray, float]]:
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        p = np.array([max(float(obj["probs"].get(e, 0.0)), 0.0) for e in EFFECTS])
        rev = float(obj.get("p_reversible", 0.5))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if p.sum() <= 0 or not np.isfinite(p).all() or not np.isfinite(rev):
        return None
    return p / p.sum(), float(min(max(rev, 0.0), 1.0))


def query_all(name: str, d: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[int, Dict[str, Any]]:
    spec = MODELS[name]
    path = os.path.join(CACHE, name.replace(":", "_").replace("/", "_") + ".jsonl")
    cache: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(path):
        for line in open(path):
            rec = json.loads(line)
            cache[rec["idx"]] = rec
    todo = [int(i) for i in idx if int(i) not in cache]

    def one(i: int) -> Dict[str, Any]:
        a = action_of(d, i)
        jpeg = marked_jpeg(os.path.join(DATA_DIR, str(d["vlm_path"][i])), a)
        t = time.perf_counter()
        try:
            raw, model_id = spec["client"](name, PROMPT.format(action=a.describe()), jpeg)
            err = None
        except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as exc:
            raw, model_id, err = "", name, f"{type(exc).__name__}: {str(exc)[:200]}"
        ms = (time.perf_counter() - t) * 1e3
        parsed = parse(raw) if raw else None
        return {"idx": i, "raw": raw[:2000], "model_id": model_id, "ms": ms, "error": err, "ok": parsed is not None,
                "probs": parsed[0].tolist() if parsed else None, "p_rev": parsed[1] if parsed else None}

    ok_ms, n_ok, n_fail = [], 0, 0
    for i in idx:
        if int(i) in cache:
            r = cache[int(i)]
            if r["ok"]:
                n_ok += 1
                ok_ms.append(r["ms"])
            else:
                n_fail += 1
    pbar = tqdm(total=len(idx), initial=len(idx) - len(todo), desc=f"VLM {name}", unit="act", dynamic_ncols=True)
    try:
        with open(path, "a") as f, ThreadPoolExecutor(spec["workers"]) as pool:
            for rec in pool.map(one, todo):
                cache[rec["idx"]] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if rec["ok"]:
                    n_ok += 1
                    ok_ms.append(rec["ms"])
                else:
                    n_fail += 1
                pbar.update(1)
                med = f"{np.median(ok_ms):.0f}ms" if ok_ms else "n/a"
                pbar.set_postfix(ok=n_ok, fail=n_fail, med_ms=med)
    finally:
        pbar.close()
    return cache


# --------------------------------------------------------------------------- #
# Scoring                                                                      #
# --------------------------------------------------------------------------- #
def score(d: Dict[str, np.ndarray], idx: np.ndarray, prob: np.ndarray, p_rev: np.ndarray) -> Dict[str, Any]:
    return effect_metrics(d["effect"][idx], prob, d["ctype"][idx], d["rev"][idx], p_rev)


def wm_on_subset(d: Dict[str, np.ndarray], sub: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Every trained world-model run re-scored on the VLM subset."""
    out: Dict[str, Any] = {}
    for p in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        run = json.load(open(p))
        z = np.load(p[:-5] + ".npz")
        cfg = out.setdefault(f"{run['arm']}_H{run['horizon']}", {s: [] for s in EVAL_SPLITS})
        for s in EVAL_SPLITS:
            pos = {int(i): k for k, i in enumerate(z[f"{s}_idx"])}
            rows = np.array([pos[int(i)] for i in sub[s]])
            cfg[s].append({"seed": run["seed"], "prob": softmax(z[f"{s}_logits"][rows]), "prev": z[f"{s}_prev"][rows]})
    return out


def macro_f1_vs_reference(y: np.ndarray, ref_probs: list, prob: np.ndarray, episodes: np.ndarray, n_boot: int,
                          seed: int = 0) -> Dict[str, Any]:
    """Paired episode-cluster bootstrap of macro-F1: reference world model (mean over its seeds) minus the VLM."""
    metric = lambda ix, p: macro_f1(y[ix], p[ix].argmax(1))  # noqa: E731
    return cluster_bootstrap(seed_mean_stat(metric, ref_probs, [prob]), episodes, n_boot=n_boot, seed=seed)


def _summarise_wm(d: Dict[str, np.ndarray], sub: Dict[str, np.ndarray], rs: list, s: str) -> Dict[str, Any]:
    ms = [score(d, sub[s], r["prob"], r["prev"]) for r in rs]
    keys = {"macro_f1": lambda m: m["macro_f1"], "refusal_f1": lambda m: m["refusal"]["f1"],
            "ece": lambda m: m["ece"], "rev_auroc_state_change": lambda m: m["rev"]["auroc_state_change"]}
    return {"seeds": [r["seed"] for r in rs],
            **{k: {"mean": float(np.nanmean([f(m) for m in ms])), "values": [f(m) for m in ms]} for k, f in keys.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen2.5vl:7b,gemini-2.5-flash,gpt-4o-mini")
    ap.add_argument("--n-per-split", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default="A3_pixels_ax_H4", help="world model for the paired bootstrap")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    with np.load(os.path.join(DATA_DIR, "blender_transitions.npz"), allow_pickle=False) as z:
        d = {k: z[k] for k in ("effect", "rev", "ctype", "split", "episode", "kind", "key", "mods", "xy",
                               "vlm_path")}
    sub = subset(d, args.n_per_split, args.seed)
    all_idx = np.concatenate([sub[s] for s in EVAL_SPLITS])
    wms = wm_on_subset(d, sub)
    result: Dict[str, Any] = {
        "script": "experiments/eval_vlm_baseline.py", "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": vars(args), "prompt": PROMPT, "subset": {s: sub[s].tolist() for s in EVAL_SPLITS},
        "models": {}, "world_models_on_subset": {cfg: {s: _summarise_wm(d, sub, rs, s) for s, rs in per.items()}
                                                 for cfg, per in sorted(wms.items())},
        "comparisons": []}
    for name in args.models.split(","):
        spec = MODELS[name]
        if spec["key"] and not read_key(spec["key"]):
            result["models"][name] = {"status": "skipped", "reason": f"{spec['key']} not available"}
            print(f"[vlm] {name}: skipped ({spec['key']} not available)")
            continue
        recs = query_all(name, d, all_idx)
        ok = [recs[int(i)] for i in all_idx if recs[int(i)]["ok"]]
        entry: Dict[str, Any] = {
            "status": "ok", "model_ids": sorted({r["model_id"] for r in ok}), "n_queried": int(len(all_idx)),
            "n_parsed": len(ok), "parse_or_call_failures": int(len(all_idx) - len(ok)),
            "latency_ms": {"median": float(np.median([r["ms"] for r in ok])) if ok else None,
                           "p90": float(np.percentile([r["ms"] for r in ok], 90)) if ok else None},
            "failure_policy": "unparsed responses scored as uniform probabilities and p_reversible=0.5",
            "splits": {}}
        for s in EVAL_SPLITS:
            prob = np.array([recs[int(i)]["probs"] or [0.2] * 5 for i in sub[s]])
            p_rev = np.array([recs[int(i)]["p_rev"] if recs[int(i)]["p_rev"] is not None else 0.5 for i in sub[s]])
            entry["splits"][s] = score(d, sub[s], prob, p_rev)
            ref = wms.get(args.reference, {}).get(s)
            if ref:
                res = macro_f1_vs_reference(d["effect"][sub[s]].astype(int), [r["prob"] for r in ref], prob,
                                            d["episode"][sub[s]], n_boot=args.n_boot)
                result["comparisons"].append({"a": args.reference, "b": name, "split": s, "metric": "macro_f1", **res})
        result["models"][name] = entry
        print(f"[vlm] {name}: parsed {len(ok)}/{len(all_idx)}, median {entry['latency_ms']['median']} ms; test "
              f"macroF1={entry['splits']['test']['macro_f1']:.3f}", flush=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[vlm] wrote {os.path.relpath(OUT, HERE)}")


if __name__ == "__main__":
    main()
