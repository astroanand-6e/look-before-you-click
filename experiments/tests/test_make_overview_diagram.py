"""The overview diagram is drawn from fixed text only and saved like the data figures (TrueType fonts)."""
from __future__ import annotations

import os

from matplotlib.text import Text

import fig_style
import make_overview_diagram


def _all_text(fig):
    return " ".join(t.get_text() for t in fig.findobj(Text))


def test_diagram_names_every_arm_backbone_and_the_shield_rule():
    fig_style.apply_style()
    text = _all_text(make_overview_diagram.draw())
    for needle in ("A0", "A1", "A2", "A3", "A4", "PPO", "Double DQN", "undo search", "denylist", "GRU",
                   r"\tau_{\mathrm{ref}}", r"\tau_{\mathrm{irr}}", "lowest-risk"):
        assert needle in text, needle


def test_main_writes_pdf_and_png_without_type3_fonts(tmp_path):
    written = make_overview_diagram.main(["--out-dir", str(tmp_path)])
    names = sorted(os.path.basename(p) for p in written)
    assert names == ["fig_framework_overview.pdf", "fig_framework_overview.png"]
    assert all(os.path.getsize(p) > 0 for p in written)
    assert b"/Type3" not in (tmp_path / "fig_framework_overview.pdf").read_bytes()
