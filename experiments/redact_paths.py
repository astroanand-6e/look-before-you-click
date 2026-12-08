"""Remove local file-system paths from files, in place, before they are committed.

JSON files (*.json): only string values change, line by line: a repository path prefix is
dropped (also one whose start was clipped, as in truncated tracebacks), then log_format.scrub,
the rule export_log.py applies to the experimental log, makes the rest repo-relative and turns
any line that still holds a local path into '<local path>'. Numbers, keys and key order are
kept. Every changed value is printed by its JSON path.
Any other file (.md, .bib, .tex, ...) is treated as text: the same rule is applied to each line,
and changed lines are printed as 'line N'. Files without a local path are never rewritten.
Exit codes: 0 clean (or redacted), 1 --check found a local path, 2 a file could not be processed.

  python redact_paths.py data/blender_summary.json results/*.json    # rewrite in place
  python redact_paths.py --check results/*.json ../paper_workspace/*.md  # exit 1 if a local path is left
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Iterator, List, Optional, Sequence, Tuple

from log_format import ABS_MARKERS, scrub

HERE = os.path.dirname(os.path.abspath(__file__))   # experiments/
REPO = os.path.dirname(HERE)
REPO_TAIL = os.path.basename(REPO) + "/"            # last folder of the repository path
QUOTES = ('"', "'")


def has_local_path(text: str) -> bool:
    return REPO_TAIL in text or any(m in text for m in ABS_MARKERS)


def _cut_repo_prefix(line: str) -> str:
    """Drop everything from the start of a path (line start or opening quote) up to the repo folder."""
    i = line.find(REPO_TAIL)
    while i >= 0:
        start = max(line.rfind(q, 0, i) for q in QUOTES) + 1
        line = line[:start] + line[i + len(REPO_TAIL):]
        i = line.find(REPO_TAIL)
    return line


def _make_relative(line: str) -> str:
    """Whole absolute paths inside the repository become repo-relative, keeping the text around them."""
    return line.replace(HERE.rstrip("/") + "/", "experiments/").replace(REPO.rstrip("/") + "/", "")


def scrub_text(text: str) -> str:
    """Per line: whole repo paths made relative, clipped repo prefixes cut, any other local path -> '<local path>'."""
    return "\n".join(scrub(_cut_repo_prefix(_make_relative(line)), HERE, REPO) for line in text.split("\n"))


def redacted(obj: Any) -> Any:
    """Copy of ``obj`` with every string value scrubbed."""
    if isinstance(obj, dict):
        return {k: redacted(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redacted(v) for v in obj]
    return scrub_text(obj) if isinstance(obj, str) else obj


def local_paths(obj: Any, path: str = "$") -> Iterator[Tuple[str, str]]:
    """(JSON path, value) of every string value that still holds a local path."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from local_paths(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from local_paths(v, f"{path}[{i}]")
    elif isinstance(obj, str) and has_local_path(obj):
        yield path, obj


def _indent(text: str) -> Optional[int]:
    """Indent of the file as written (the producing scripts use 1, 2 or none)."""
    lines = text.splitlines()
    if len(lines) < 2:
        return None
    return (len(lines[1]) - len(lines[1].lstrip(" "))) or None


def _is_json(path: str) -> bool:
    return path.endswith(".json")


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def text_local_lines(text: str) -> List[str]:
    """'line N' (1-based) of every line of a text file that holds a local path."""
    return [f"line {i}" for i, line in enumerate(text.split("\n"), 1) if has_local_path(line)]


def find_local_paths(path: str) -> List[str]:
    """Locations of local paths left in ``path``: JSON paths for .json files, 'line N' otherwise."""
    text = _read(path)
    if _is_json(path):
        return [p for p, _ in local_paths(json.loads(text))]
    return text_local_lines(text)


def _redact_json(path: str, text: str) -> List[str]:
    obj = json.loads(text)
    changed = [p for p, _ in local_paths(obj)]
    if changed:
        clean = redacted(obj)
        left = [p for p, _ in local_paths(clean)]
        if left:
            raise RuntimeError(f"{path}: local paths left after redaction at {left}")
        with open(path, "w") as f:
            json.dump(clean, f, indent=_indent(text))
    return changed


def _redact_text(path: str, text: str) -> List[str]:
    changed = text_local_lines(text)
    if changed:
        clean = scrub_text(text)
        left = text_local_lines(clean)
        if left:
            raise RuntimeError(f"{path}: local paths left after redaction at {left}")
        with open(path, "w") as f:
            f.write(clean)
    return changed


def redact_file(path: str) -> List[str]:
    """Rewrite ``path`` without local paths; returns where values changed (JSON paths or 'line N')."""
    text = _read(path)
    return _redact_json(path, text) if _is_json(path) else _redact_text(path, text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true", help="only report; exit 1 if a local path is left")
    args = ap.parse_args(argv)
    found_any, failed = False, False
    for path in args.files:
        try:
            found = find_local_paths(path) if args.check else redact_file(path)
        except (OSError, ValueError) as exc:  # unreadable file or invalid JSON: report it, check the rest
            print(f"[redact] {os.path.relpath(path)}: cannot process: {exc}", file=sys.stderr)
            failed = True
            continue
        found_any = found_any or bool(found)
        for p in found:
            print(f"[{'local path' if args.check else 'redacted'}] {os.path.relpath(path)}: {p}")
    if not found_any and not failed:
        print(f"[redact] no local paths in {len(args.files)} file(s)")
    if failed:
        return 2
    return 1 if args.check and found_any else 0


if __name__ == "__main__":
    sys.exit(main())
