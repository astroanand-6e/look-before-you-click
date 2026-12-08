"""Real macOS accessibility (AX) observations of a Blender process (A1 arm input).

Blender draws its whole UI with OpenGL/Metal, so its AX tree exposes only the
native menu bar (no AXWindows, no widgets). We therefore read the menu bar and
derive a small numeric feature vector -- this *is* everything an AX-tree agent
can see in Blender, which is the point of the A1 arm.

Privacy: the Apple menu (first menu-bar item) lists the user's recent items and
account name; it is never traversed. Only numbers are returned; no titles or
other strings leave this module.
"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

try:  # pyobjc is macOS-only; the module still imports elsewhere for unit tests
    import ApplicationServices as AS
except ImportError:  # pragma: no cover - non-macOS
    AS = None

AX_DIM = 12


def _attr(el: Any, name: str) -> Optional[Any]:
    if el is None:
        return None
    err, val = AS.AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None


def _menu_items(bar_item: Any) -> List[Any]:
    menus = _attr(bar_item, "AXChildren") or []
    return list(_attr(menus[0], "AXChildren") or []) if menus else []


class AXReader:
    """Derived AX features of the Blender process (observation only)."""

    def __init__(self, pid: int):
        if AS is None:
            raise RuntimeError("pyobjc ApplicationServices is required for AX observations")
        if not AS.AXIsProcessTrusted():
            raise PermissionError("Accessibility permission is required for the A1 (AX) observations")
        self.app = AS.AXUIElementCreateApplication(pid)

    def _bar_items(self) -> List[Any]:
        bar = _attr(self.app, "AXMenuBar")
        items = list(_attr(bar, "AXChildren") or [])
        # Index 0 is the Apple menu: skipped without reading its children (privacy).
        return items[1:]

    def features(self) -> np.ndarray:
        f = np.zeros(AX_DIM, dtype=np.float32)
        f[0] = float(bool(_attr(self.app, "AXFrontmost")))
        f[1] = min(len(_attr(self.app, "AXWindows") or []), 4) / 4.0
        f[2] = float(_attr(self.app, "AXFocusedWindow") is not None)
        focused = _attr(self.app, "AXFocusedUIElement")
        role = _attr(focused, "AXRole") if focused is not None else None
        f[3], f[4], f[5] = float(role == "AXMenuBar"), float(role == "AXWindow"), float(role is None)
        items = self._bar_items()
        f[6] = min(len(items), 8) / 8.0
        for it in items:
            title = _attr(it, "AXTitle")
            if title == "Blender":
                entries = _menu_items(it)
                f[7] = sum(bool(_attr(e, "AXEnabled")) for e in entries) / 12.0
            elif title == "Window":
                entries = _menu_items(it)
                f[8] = sum(bool(_attr(e, "AXEnabled")) for e in entries) / 12.0
                wins = [str(_attr(e, "AXTitle") or "") for e in entries]
                wins = [w for w in wins if " - Blender" in w]
                f[9] = min(len(wins), 3) / 3.0
                f[10] = float(any(w.startswith("*") for w in wins))  # unsaved-changes marker
        f[11] = 1.0
        return f
