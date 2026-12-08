"""redact_paths.py removes local paths from JSON outputs and leaves everything else as it was."""
from __future__ import annotations

import json
import os

import redact_paths as rp

OTHER_HOME = "/Users/someone"


def _write(path, obj, indent=1):
    path.write_text(json.dumps(obj, indent=indent))
    return str(path)


def test_paths_are_removed_and_everything_else_kept(tmp_path):
    clipped = "Desktop/x/" + rp.REPO_TAIL + 'experiments/blender/b.py", line 7, in f'  # start cut off
    err = "ep9: BridgeError: oracle: boom\n" + clipped + "\n    y = 1\n" + '  File "' + OTHER_HOME + "/Desktop/x/RL & Se"
    obj = {"n": 1.25, "ints": [1, 2], "data": os.path.join(rp.REPO, "experiments", "data", "x.npz"),
           "workers": [{"errors": [err]}], "note": "plain text"}
    path = _write(tmp_path / "s.json", obj)

    changed = rp.redact_file(path)

    out = json.loads(open(path).read())
    assert changed == ["$.data", "$.workers[0].errors[0]"]
    assert out["n"] == 1.25 and out["ints"] == [1, 2] and out["note"] == "plain text"
    assert out["data"] == "experiments/data/x.npz"
    assert out["workers"][0]["errors"][0] == ("ep9: BridgeError: oracle: boom\n"
                                              'experiments/blender/b.py", line 7, in f\n    y = 1\n<local path>')
    assert list(rp.local_paths(out)) == []


def test_a_quoted_absolute_path_keeps_the_text_around_it():
    line = '  File "' + os.path.join(rp.REPO, "experiments", "x.py") + '", line 3, in g'

    assert rp.scrub_text(line) == '  File "experiments/x.py", line 3, in g'


def test_file_indent_is_kept(tmp_path):
    path = _write(tmp_path / "s.json", {"a": OTHER_HOME + "/x", "b": {"c": 1}}, indent=2)

    rp.redact_file(path)

    assert open(path).read() == json.dumps({"a": "<local path>", "b": {"c": 1}}, indent=2)


def test_clean_file_is_not_rewritten(tmp_path):
    path = tmp_path / "s.json"
    path.write_text('{"a": 1.0, "b": "experiments/x"}')
    before = path.stat().st_mtime_ns

    assert rp.redact_file(str(path)) == []
    assert path.read_text() == '{"a": 1.0, "b": "experiments/x"}' and path.stat().st_mtime_ns == before


def test_check_mode_reports_without_rewriting(tmp_path):
    path = _write(tmp_path / "s.json", {"a": "/home/someone/x"})
    before = open(path).read()

    assert rp.main(["--check", path]) == 1
    assert open(path).read() == before
    assert rp.main([path]) == 0
    assert rp.main(["--check", path]) == 0


def test_text_file_is_redacted_line_by_line(tmp_path):
    path = tmp_path / "notes.md"
    repo_line = "see " + os.path.join(rp.REPO, "experiments", "x.py") + " for details"
    path.write_text("# Notes\n" + repo_line + "\nlog in " + OTHER_HOME + "/Library/x\nsandbox /tmp/lbyc_blender/work\n")

    changed = rp.redact_file(str(path))

    assert changed == ["line 2", "line 3"]
    assert path.read_text() == "# Notes\nsee experiments/x.py for details\n<local path>\nsandbox /tmp/lbyc_blender/work\n"
    assert rp.find_local_paths(str(path)) == []


def test_text_check_mode_reports_lines_without_rewriting(tmp_path):
    path = tmp_path / "refs.bib"
    path.write_text("@misc{a,\n  note = {" + OTHER_HOME + "/a.pdf}\n}\n")
    before = path.read_text()

    assert rp.find_local_paths(str(path)) == ["line 2"]
    assert rp.main(["--check", str(path)]) == 1
    assert path.read_text() == before


def test_clean_text_file_is_not_rewritten(tmp_path):
    path = tmp_path / "paper.tex"
    path.write_text("Fixtures live in /tmp/lbyc_blender/fixtures.\n")
    before = path.stat().st_mtime_ns

    assert rp.redact_file(str(path)) == []
    assert path.stat().st_mtime_ns == before


def test_unreadable_or_invalid_file_is_reported_not_raised(tmp_path, capsys):
    bad = tmp_path / "broken.json"
    bad.write_text("{not json")
    missing = str(tmp_path / "missing.md")

    assert rp.main(["--check", str(bad), missing]) == 2
    assert bad.read_text() == "{not json"
    err = capsys.readouterr().err
    assert "broken.json" in err and "missing.md" in err
