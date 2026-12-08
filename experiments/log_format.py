"""Markdown helpers for export_log.py.

They only format values that are already in the experiment JSON files (rounding for display);
they never compute new metrics.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

ABS_MARKERS = ("/Users/", "/home/", "/private/", "/var/folders/")
LOCAL = "<local path>"


def fmt(x: Any, nd: int = 3) -> str:
    """One table cell: ints stay ints, floats get ``nd`` decimals, None -> 'n/a'."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def mean_std(d: Optional[Dict[str, Any]], nd: int = 3) -> str:
    """'mean ± std' of a {mean, std, ...} entry (std across seeds), or 'n/a'."""
    if not isinstance(d, dict) or d.get("mean") is None:
        return "n/a"
    if d.get("std") is None:
        return fmt(d["mean"], nd)
    return f"{fmt(d['mean'], nd)} ± {fmt(d['std'], nd)}"


def mean_ci(d: Optional[Dict[str, Any]], nd: int = 3, ci_key: str = "ci95") -> str:
    """'mean [lo, hi]' of a {mean, ci95, ...} entry, or 'n/a'."""
    if not isinstance(d, dict) or d.get("mean") is None:
        return "n/a"
    lo, hi = (d.get(ci_key) or [None, None])[:2]
    if lo is None or hi is None:
        return fmt(d["mean"], nd)
    return f"{fmt(d['mean'], nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def value_ci(value: Any, ci: Optional[Sequence[Any]], nd: int = 3) -> str:
    """'value [lo, hi]' for a point estimate stored next to its interval."""
    if value is None:
        return "n/a"
    if not ci or ci[0] is None or ci[1] is None:
        return fmt(value, nd)
    return f"{fmt(value, nd)} [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"


def md_table(header: Sequence[str], rows: Iterable[Sequence[Any]], nd: int = 3) -> List[str]:
    """A markdown table; non-string cells go through ``fmt``."""
    cell = lambda c: c if isinstance(c, str) else fmt(c, nd)  # noqa: E731
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return out + [""]


def pending(rel: str) -> List[str]:
    return [f"_PENDING: `experiments/{rel}` has not been produced yet; no numbers are reported for this part._", ""]


def scrub(obj: Any, exp_root: str, repo_root: str) -> Any:
    """Copy of ``obj`` with absolute paths made repo-relative; other local paths become '<local path>'."""
    if isinstance(obj, dict):
        return {k: scrub(v, exp_root, repo_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, exp_root, repo_root) for v in obj]
    if not isinstance(obj, str):
        return obj
    s = obj.replace(exp_root.rstrip("/") + "/", "experiments/").replace(repo_root.rstrip("/") + "/", "")
    return LOCAL if any(m in s for m in ABS_MARKERS) else s


def code_block(obj: Any) -> List[str]:
    return ["```json", json.dumps(obj, indent=1), "```", ""]


def source(rel: str, js: Dict[str, Any], seeds: Any = None, extra: str = "") -> str:
    """One provenance line: the JSON file, the script/command recorded in it, and the seeds."""
    parts = [f"Source: `experiments/{rel}`"]
    if js.get("script"):
        parts.append(f"script `{js['script']}`")
    if js.get("command"):
        parts.append(f"command `{js['command']}`")
    if seeds is not None:
        parts.append(f"seeds {json.dumps(seeds)}")
    if extra:
        parts.append(extra)
    return "; ".join(parts) + "."
