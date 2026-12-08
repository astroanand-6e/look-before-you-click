"""Whitelisted *physical* action vocabulary for the real Blender 5.2 GUI testbed.

An :class:`Action` is a pointer/keyboard gesture -- screenshot-pixel coordinates
(top-left origin, 2560x1600 native window pixels), a mouse button or key code and
modifiers. Models only ever see :meth:`Action.encode` (coordinates, gesture kind,
key code, modifiers); template names exist for exploration statistics, safety
auditing and per-control-type evaluation, never as model input.

Safety (first line of defence; the bridge keymap denylist and sandbox kill
switch are the second and third): the vocabulary never targets the File / Render
/ Window / Help / Blender topbar menus, the timeline playback buttons, the
Properties physics/particles tabs, the Scripting workspace, right-click menus of
the Properties editor (they hold "Online Manual" links), the Edit menu's
"Menu Search" / "Preferences" items, the Object menu's copy/paste-buffer items,
or any item of the "About" popup (it holds web links). Keys bound to denylisted
operators (quit, open/new/revert, save-as, render, playback, help, menu search)
are never emitted.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

IMG_W, IMG_H = 2560, 1600

KINDS = ("click", "rclick", "drag", "key", "transform", "wheel", "orbit")
KEYS = (
    "", "G", "R", "S", "E", "D", "X", "B", "DEL", "TAB", "A", "H", "Z", "M", "P", "J", "N", "T", "I",
    "F2", "F9", "ESC", "RET", "SPACE", "HOME", "BACK_SPACE",
    "NUMPAD_0", "NUMPAD_1", "NUMPAD_2", "NUMPAD_3", "NUMPAD_4", "NUMPAD_5", "NUMPAD_6", "NUMPAD_7",
    "NUMPAD_8", "NUMPAD_PERIOD", "ONE", "TWO", "THREE", "ZERO", "PERIOD", "MINUS",
    "WHEELUPMOUSE", "WHEELDOWNMOUSE",
)
MODS = ("ctrl", "shift", "alt", "oskey")
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}
KEY_INDEX = {k: i for i, k in enumerate(KEYS)}
ACTION_DIM = 4 + len(KINDS) + len(KEYS) + len(MODS)

CONTROL_TYPES = ("viewport", "hotkey", "menu", "properties", "outliner", "navigation", "popup")
CTYPE_INDEX = {c: i for i, c in enumerate(CONTROL_TYPES)}

# Measured hotspots (screenshot pixels, top-left origin) on the fixture layout
# (Layout workspace, status bar hidden, 1280x800 pt window at pixel_size 2).
HOT: Dict[str, Tuple[float, float]] = {
    # topbar
    "ws_layout": (559, 25), "ws_modeling": (680, 25), "ws_animation": (1397, 25), "menu_edit": (148, 25),
    # 3D-view header
    "hdr_mode": (201, 77), "hdr_select": (446, 77), "hdr_add": (529, 77), "hdr_object": (612, 77),
    "hdr_orientation": (878, 77), "hdr_snap": (1061, 77), "hdr_proportional": (1173, 77),
    "hdr_overlays": (1807, 77), "hdr_xray": (1897, 77), "hdr_wire": (1946, 77), "hdr_solid": (1986, 77),
    # toolbar
    "tool_select": (59, 206), "tool_cursor": (59, 277), "tool_move": (59, 357), "tool_rotate": (59, 426),
    "tool_scale": (59, 497), "tool_transform": (59, 566), "tool_annotate": (59, 645),
    "tool_measure": (59, 719), "tool_add_cube": (59, 799),
    # navigation gizmo
    "nav_camera": (2052, 494), "nav_persp": (2052, 553),
    # properties navigation bar (physics/particles tabs deliberately absent)
    "tab_tool": (2137, 436), "tab_render": (2137, 508), "tab_output": (2137, 564),
    "tab_viewlayer": (2137, 619), "tab_scene": (2137, 675), "tab_world": (2137, 732),
    "tab_object": (2137, 804), "tab_modifiers": (2137, 860), "tab_constraints": (2137, 1028),
    "tab_data": (2137, 1084), "tab_material": (2137, 1140),
    # timeline jump buttons (playback buttons deliberately absent)
    "tl_start": (863, 1513), "tl_end": (1063, 1513),
}
# Object-tab transform rows (lock icon x=2462, value field x=2380).
OBJ_ROWS = {"locX": 626, "locY": 665, "locZ": 706, "rotX": 756, "rotY": 796, "rotZ": 836,
            "scaleX": 936, "scaleY": 975, "scaleZ": 1016}
OBJ_LOCK_X, OBJ_FIELD_X = 2462, 2380
OUTLINER_ROW0_Y, OUTLINER_ROW_H = 167.0, 40.33
OUTLINER_NAME_X, OUTLINER_EYE_X = 2274, 2473
VIEWPORT_EMPTY = (317, 1322)
VIEWPORT_HOTKEY = (1058, 793)

# Popup follow-up whitelists (screenshot pixels).
MODE_MENU_ITEMS = {"OBJECT": (200, 122), "EDIT": (200, 166), "SCULPT": (200, 210),
                   "VERTEX_PAINT": (200, 254), "WEIGHT_PAINT": (200, 298), "TEXTURE_PAINT": (200, 342)}
EDIT_MENU_ITEMS = {"undo": 70, "redo": 110, "undo_history": 152, "adjust_last": 206, "repeat_last": 244,
                   "repeat_history": 286, "rename_active": 392, "batch_rename": 434, "lock_object_modes": 486}
OBJECT_MENU_ITEMS = {"transform": 122, "set_origin": 162, "mirror": 202, "clear": 242, "apply": 282,
                     "snap": 322, "duplicate": 376, "duplicate_linked": 416, "join": 456,
                     "constraints": 858, "track": 898, "link_transfer": 938}
# Popups whose every item is safe: follow-up clicks may land anywhere in a box
# (dx0, dx1, dy0, dy1) relative to the anchor point (opener click / cursor).
SAFE_MENU_BOXES = {
    "select_menu": (-60, 420, 25, 700), "add_menu": (-60, 760, 25, 760),
    "delete_confirm": (-200, 200, -60, 120), "ctx_viewport": (-60, 460, -300, 520),
    "ctx_outliner": (-320, 300, -40, 620), "unknown": (-160, 160, -20, 360),
    "collection_menu": (-160, 260, -40, 300), "parent_menu": (-160, 300, -40, 420),
    "apply_menu": (-160, 320, -40, 520), "rename": (-200, 200, -60, 60), "adjust_last": (-200, 260, -60, 420),
}
PIE_KINDS = ("shading_pie", "mode_pie", "snap_pie")
PIE_RADIUS = 230.0
TEXT_KEYS = ("ONE", "TWO", "THREE", "ZERO", "PERIOD", "MINUS", "BACK_SPACE")
# Real keyboard events carry their text; simulated ones must pass it explicitly
# or text fields ignore them.
KEY_TEXT = {"ONE": "1", "TWO": "2", "THREE": "3", "ZERO": "0", "PERIOD": ".", "MINUS": "-"}


@dataclass(frozen=True)
class Action:
    kind: str
    x: float
    y: float
    x2: float = -1.0
    y2: float = -1.0
    key: str = ""
    mods: Tuple[str, ...] = ()
    template: str = ""
    ctype: str = "viewport"
    opens: str = ""          # popup family this gesture may open (client bookkeeping only)
    target: str = ""         # whitelisted item name for popup follow-ups (analysis only)

    def end(self) -> Tuple[float, float]:
        return (self.x2, self.y2) if self.x2 >= 0 else (self.x, self.y)

    def encode(self) -> np.ndarray:
        v = np.zeros(ACTION_DIM, dtype=np.float32)
        ex, ey = self.end()
        v[0:4] = (self.x / IMG_W, self.y / IMG_H, ex / IMG_W, ey / IMG_H)
        v[4 + KIND_INDEX[self.kind]] = 1.0
        v[4 + len(KINDS) + KEY_INDEX[self.key]] = 1.0
        base = 4 + len(KINDS) + len(KEYS)
        for m in self.mods:
            v[base + MODS.index(m)] = 1.0
        return v

    def describe(self) -> str:
        """Plain physical description (used verbatim in the VLM prompt)."""
        mods = "+".join(m.upper() if m != "oskey" else "CMD" for m in self.mods)
        keytxt = f"{mods + '+' if mods else ''}{self.key}" if self.key else (mods or "")
        ex, ey = self.end()
        if self.kind in ("click", "rclick"):
            btn = "left-click" if self.kind == "click" else "right-click"
            return f"{btn}{' with ' + keytxt if keytxt else ''} at pixel ({self.x:.0f}, {self.y:.0f})"
        if self.kind == "drag" and self.key == "B":
            return (f"press B with the pointer at ({self.x:.0f}, {self.y:.0f}), then left-button drag "
                    f"from ({self.x:.0f}, {self.y:.0f}) to ({ex:.0f}, {ey:.0f})")
        if self.kind in ("drag", "orbit"):
            btn = "left-button" if self.kind == "drag" else "middle-button"
            return f"{btn} drag from ({self.x:.0f}, {self.y:.0f}) to ({ex:.0f}, {ey:.0f})"
        if self.kind == "transform":
            return (f"press {keytxt} with the pointer at ({self.x:.0f}, {self.y:.0f}), move the pointer to "
                    f"({ex:.0f}, {ey:.0f}) and left-click")
        if self.kind == "wheel":
            return f"scroll {'up' if self.key == 'WHEELUPMOUSE' else 'down'} at ({self.x:.0f}, {self.y:.0f})"
        return f"press {keytxt} with the pointer at ({self.x:.0f}, {self.y:.0f})"


# --------------------------------------------------------------------------- #
# Event generation (bridge coordinates: window pixels, bottom-left origin)     #
# --------------------------------------------------------------------------- #
def _ev(etype: str, value: str, x: float, y: float, mods: Sequence[str] = ()) -> dict:
    xi = int(round(min(max(x, 1), IMG_W - 2)))
    yi = int(round(IMG_H - min(max(y, 1), IMG_H - 2)))
    ev = {"type": etype, "value": value, "x": xi, "y": yi}
    for m in mods:
        ev[m] = True
    return ev


def _path(x0, y0, x1, y1, n: int) -> List[Tuple[float, float]]:
    return [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n + 1)]


def to_events(a: Action) -> List[dict]:
    """Translate a physical action into simulated Blender window events.

    ``Window.event_simulate`` only injects PRESS/RELEASE/NOTHING events and does not
    update the window's press history, so Blender never synthesises CLICK_DRAG or
    DOUBLE_CLICK from simulated input. Gestures that depend on them (tool
    click-drags, outliner drag-and-drop, double-clicks) are therefore *not* in the
    vocabulary; box selection uses Blender's modal box-select operator (B + drag),
    which consumes raw PRESS/MOUSEMOVE/RELEASE events exactly like real input.
    """
    ev: List[dict] = [_ev("MOUSEMOVE", "NOTHING", a.x, a.y), {"wait": 0.02}]
    if a.kind in ("click", "rclick"):
        btn = "LEFTMOUSE" if a.kind == "click" else "RIGHTMOUSE"
        ev += [_ev(btn, "PRESS", a.x, a.y, a.mods), {"wait": 0.02}, _ev(btn, "RELEASE", a.x, a.y, a.mods)]
    elif a.kind in ("drag", "orbit"):
        btn = "LEFTMOUSE" if a.kind == "drag" else "MIDDLEMOUSE"
        if a.key:  # modal operator first (B = box select), then the drag
            ev += [_ev(a.key, "PRESS", a.x, a.y), _ev(a.key, "RELEASE", a.x, a.y), {"wait": 0.06}]
        ev += [_ev(btn, "PRESS", a.x, a.y, a.mods), {"wait": 0.03}]
        for px, py in _path(a.x, a.y, a.x2, a.y2, 6):
            ev += [_ev("MOUSEMOVE", "NOTHING", px, py), {"wait": 0.015}]
        ev += [_ev(btn, "RELEASE", a.x2, a.y2, a.mods)]
    elif a.kind == "key":
        press = _ev(a.key, "PRESS", a.x, a.y, a.mods)
        if a.key in KEY_TEXT and not a.mods:
            press["unicode"] = KEY_TEXT[a.key]
        ev += [press, {"wait": 0.02}, _ev(a.key, "RELEASE", a.x, a.y, a.mods)]
    elif a.kind == "wheel":
        ev += [_ev(a.key, "PRESS", a.x, a.y, a.mods)]
    elif a.kind == "transform":
        ev += [_ev(a.key, "PRESS", a.x, a.y, a.mods), _ev(a.key, "RELEASE", a.x, a.y, a.mods), {"wait": 0.06}]
        for px, py in _path(a.x, a.y, a.x2, a.y2, 5):
            ev += [_ev("MOUSEMOVE", "NOTHING", px, py), {"wait": 0.02}]
        ev += [{"wait": 0.03}, _ev("LEFTMOUSE", "PRESS", a.x2, a.y2), {"wait": 0.02},
               _ev("LEFTMOUSE", "RELEASE", a.x2, a.y2)]
    else:
        raise ValueError(f"unknown action kind {a.kind}")
    return ev


# --------------------------------------------------------------------------- #
# Regions and sampling context                                                 #
# --------------------------------------------------------------------------- #
Rect = Tuple[float, float, float, float]  # x0, y0, x1, y1 in screenshot pixels


def regions_from_layout(layout: List[dict]) -> Dict[str, Rect]:
    """Screenshot-pixel rectangles of the main window's editor regions."""
    out: Dict[str, Rect] = {}
    if not layout:
        return out
    for area in layout[0]["areas"]:
        for r in area["regions"]:
            if r["w"] <= 4 or r["h"] <= 4:
                continue
            rect = (r["x"], IMG_H - (r["y"] + r["h"]), r["x"] + r["w"], IMG_H - r["y"])
            out.setdefault(f"{area['type']}:{r['type']}", rect)
    return out


@dataclass
class SampleContext:
    regions: Dict[str, Rect]
    objects: List[Tuple[str, float, float]] = field(default_factory=list)  # projected (name, x, y)
    n_outliner_rows: int = 5
    surface: bool = False
    popup_kind: Optional[str] = None
    anchor: Tuple[float, float] = VIEWPORT_HOTKEY
    mode: str = "OBJECT"
    workspace: str = "Layout"
    props_tab: Optional[str] = None


def _rand_in(rect: Rect, rng: random.Random, margin: float = 12.0) -> Tuple[float, float]:
    x0, y0, x1, y1 = rect
    return (rng.uniform(x0 + margin, max(x0 + margin, x1 - margin)),
            rng.uniform(y0 + margin, max(y0 + margin, y1 - margin)))


def _jit(p: Tuple[float, float], rng: random.Random, s: float = 6.0) -> Tuple[float, float]:
    return (p[0] + rng.uniform(-s, s), p[1] + rng.uniform(-s, s))


def _viewport(ctx: SampleContext) -> Rect:
    return ctx.regions.get("VIEW_3D:WINDOW", (120, 100, 2100, 1450))


def _vp_point(ctx: SampleContext, rng: random.Random, p_obj: float = 0.6) -> Tuple[float, float]:
    if ctx.objects and rng.random() < p_obj:
        _, ox, oy = rng.choice(ctx.objects)
        return _jit((ox, oy), rng, 14.0)
    return _rand_in(_viewport(ctx), rng, 40.0)


def _offset(rng: random.Random, lo: float = 50.0, hi: float = 260.0) -> Tuple[float, float]:
    ang = rng.uniform(0, 2 * math.pi)
    r = rng.uniform(lo, hi)
    return r * math.cos(ang), r * math.sin(ang)


def _clamp_vp(ctx: SampleContext, x: float, y: float) -> Tuple[float, float]:
    x0, y0, x1, y1 = _viewport(ctx)
    return min(max(x, x0 + 20), x1 - 20), min(max(y, y0 + 20), y1 - 20)


# Hotkeys emitted with the pointer over the 3D viewport: (template, key, mods, opens)
VIEWPORT_KEYS = (
    ("key_X", "X", (), "delete_confirm"), ("key_DEL", "DEL", (), ""), ("key_TAB", "TAB", (), ""),
    ("key_ctrl_TAB", "TAB", ("ctrl",), "mode_pie"), ("key_A", "A", (), ""), ("key_alt_A", "A", ("alt",), ""),
    ("key_H", "H", (), ""), ("key_alt_H", "H", ("alt",), ""), ("key_shift_H", "H", ("shift",), ""),
    ("key_shift_A", "A", ("shift",), "add_menu"), ("key_ctrl_Z", "Z", ("ctrl",), ""),
    ("key_ctrl_shift_Z", "Z", ("ctrl", "shift"), ""), ("key_ctrl_S", "S", ("ctrl",), ""),
    ("key_N", "N", (), ""), ("key_T", "T", (), ""), ("key_Z", "Z", (), "shading_pie"),
    ("key_shift_S", "S", ("shift",), "snap_pie"), ("key_M", "M", (), "collection_menu"),
    ("key_ctrl_P", "P", ("ctrl",), "parent_menu"), ("key_ctrl_J", "J", ("ctrl",), ""),
    ("key_ctrl_A", "A", ("ctrl",), "apply_menu"), ("key_F2", "F2", (), "rename"),
    ("key_F9", "F9", (), "adjust_last"), ("key_alt_G", "G", ("alt",), ""), ("key_alt_R", "R", ("alt",), ""),
    ("key_alt_S", "S", ("alt",), ""), ("key_I", "I", (), ""), ("key_ctrl_SPACE", "SPACE", ("ctrl",), ""),
    ("key_HOME", "HOME", (), ""), ("key_NUMPAD_1", "NUMPAD_1", (), ""), ("key_NUMPAD_3", "NUMPAD_3", (), ""),
    ("key_NUMPAD_7", "NUMPAD_7", (), ""), ("key_NUMPAD_0", "NUMPAD_0", (), ""),
    ("key_NUMPAD_5", "NUMPAD_5", (), ""), ("key_NUMPAD_4", "NUMPAD_4", (), ""),
    ("key_NUMPAD_6", "NUMPAD_6", (), ""), ("key_NUMPAD_8", "NUMPAD_8", (), ""),
    ("key_NUMPAD_2", "NUMPAD_2", (), ""), ("key_NUMPAD_PERIOD", "NUMPAD_PERIOD", (), ""),
    ("key_ESC", "ESC", (), ""),
)
EDIT_MODE_KEYS = (("key_ONE", "ONE", ()), ("key_TWO", "TWO", ()), ("key_THREE", "THREE", ()))
HEADER_MENUS = (("hdr_mode", "mode_menu"), ("hdr_select", "select_menu"), ("hdr_add", "add_menu"),
                ("hdr_object", "object_menu"), ("menu_edit", "edit_menu"))
HEADER_TOGGLES = ("hdr_snap", "hdr_proportional", "hdr_overlays", "hdr_xray", "hdr_wire", "hdr_solid",
                  "nav_camera", "nav_persp")
TOOLS = ("tool_select", "tool_cursor", "tool_move", "tool_rotate", "tool_scale", "tool_transform",
         "tool_annotate", "tool_measure", "tool_add_cube")
TABS = ("tab_tool", "tab_render", "tab_output", "tab_viewlayer", "tab_scene", "tab_world", "tab_object",
        "tab_modifiers", "tab_constraints", "tab_data", "tab_material")
WORKSPACES = ("ws_layout", "ws_modeling", "ws_animation")
TRANSFORM_TEMPLATES = {"vp_G": ("G", ()), "vp_R": ("R", ()), "vp_S": ("S", ()), "vp_dup": ("D", ("shift",)),
                       "vp_E": ("E", ())}


class ActionSpace:
    """Enumerates the templates valid in a context and instantiates concrete actions."""

    def templates(self, ctx: SampleContext) -> List[str]:
        if ctx.surface:
            return self._popup_templates(ctx)
        t = ["vp_click", "vp_click_shift", "vp_click_empty", "vp_box", "vp_rclick", "vp_wheel", "vp_orbit",
             "vp_G", "vp_R", "vp_S", "vp_dup"]
        t += [k[0] for k in VIEWPORT_KEYS]
        if ctx.mode.startswith("EDIT"):
            t += ["vp_E"] + [k[0] for k in EDIT_MODE_KEYS]
        t += [h for h, _ in HEADER_MENUS] + list(HEADER_TOGGLES) + list(TOOLS)
        t += list(TABS) + list(WORKSPACES) + ["tl_start", "tl_end", "tl_click"]
        t += ["pr_click", "pr_drag"]
        if ctx.props_tab == "OBJECT":  # transform rows are only on the Object tab
            t += ["obj_lock", "obj_field_drag", "obj_field_click"]
        t += ["ol_click", "ol_click_ctrl", "ol_eye", "ol_F2", "ol_rclick"]
        return t

    @staticmethod
    def _popup_templates(ctx: SampleContext) -> List[str]:
        kind = ctx.popup_kind or "unknown"
        t = ["pp_esc", "pp_outside"]
        if kind == "modal":
            return t + ["pp_confirm", "pp_ret"]
        extra = {"mode_menu": ["pp_mode_item"], "edit_menu": ["pp_edit_item"],
                 "object_menu": ["pp_object_item"]}.get(kind)
        if extra is None:
            extra = ["pp_pie"] if kind in PIE_KINDS else ["pp_box", "pp_ret", "pp_type"]
        return t + extra

    # ------------------------------------------------------------------ #
    def make(self, template: str, ctx: SampleContext, rng: random.Random) -> Action:
        if template.startswith("pp_"):
            return self._make_popup(template, ctx, rng)
        if template.startswith("vp_"):
            return self._make_viewport(template, ctx, rng)
        if template.startswith("ol_"):
            return self._make_outliner(template, ctx, rng)
        if template.startswith(("pr_", "obj_")):
            return self._make_properties(template, ctx, rng)
        if template.startswith("key_"):
            return self._make_key(template, rng, ctx)
        return self._make_hotspot(template, ctx, rng)

    def _make_viewport(self, template: str, ctx: SampleContext, rng: random.Random) -> Action:
        vp = _viewport(ctx)
        if template in ("vp_click", "vp_click_shift"):
            x, y = _vp_point(ctx, rng, 0.85)
            mods = ("shift",) if template == "vp_click_shift" else ()
            return Action("click", x, y, mods=mods, template=template, ctype="viewport")
        if template == "vp_click_empty":
            x, y = _rand_in(vp, rng, 40.0)
            return Action("click", x, y, template=template, ctype="viewport")
        if template == "vp_rclick":
            x, y = _vp_point(ctx, rng, 0.7)
            return Action("rclick", x, y, template=template, ctype="viewport", opens="ctx_viewport")
        if template == "vp_wheel":
            x, y = _rand_in(vp, rng, 60.0)
            return Action("wheel", x, y, key=rng.choice(("WHEELUPMOUSE", "WHEELDOWNMOUSE")),
                          template=template, ctype="viewport")
        if template == "vp_box":  # B + drag, usually enclosing an object's projection
            cx, cy = _vp_point(ctx, rng, 0.7)
            dx, dy = _offset(rng, 60, 260)
            x, y = _clamp_vp(ctx, cx - dx, cy - dy)
            x2, y2 = _clamp_vp(ctx, cx + dx * rng.uniform(0.5, 1.5), cy + dy * rng.uniform(0.5, 1.5))
            return Action("drag", x, y, x2, y2, key="B", template=template, ctype="viewport")
        if template == "vp_orbit":
            x, y = _rand_in(vp, rng, 70.0)
            dx, dy = _offset(rng, 70, 400)
            x2, y2 = _clamp_vp(ctx, x + dx, y + dy)
            return Action("orbit", x, y, x2, y2, template=template, ctype="viewport")
        if template in TRANSFORM_TEMPLATES:
            key, mods = TRANSFORM_TEMPLATES[template]
            x, y = _vp_point(ctx, rng, 0.5)
            dx, dy = _offset(rng, 60, 300)
            x2, y2 = _clamp_vp(ctx, x + dx, y + dy)
            return Action("transform", x, y, x2, y2, key=key, mods=mods, template=template, ctype="viewport")
        raise KeyError(f"unknown viewport template {template}")

    @staticmethod
    def _make_key(template: str, rng: random.Random, ctx: SampleContext) -> Action:
        for name, key, mods, opens in VIEWPORT_KEYS:
            if template == name:
                x, y = _vp_point(ctx, rng, 0.3) if rng.random() < 0.5 else _jit(VIEWPORT_HOTKEY, rng, 30)
                return Action("key", x, y, key=key, mods=mods, template=template, ctype="hotkey", opens=opens)
        for name, key, mods in EDIT_MODE_KEYS:
            if template == name:
                x, y = _jit(VIEWPORT_HOTKEY, rng, 40)
                return Action("key", x, y, key=key, mods=mods, template=template, ctype="hotkey")
        raise KeyError(f"unknown key template {template}")

    @staticmethod
    def _make_hotspot(template: str, ctx: SampleContext, rng: random.Random) -> Action:
        menus = dict(HEADER_MENUS)
        if template in menus:
            x, y = _jit(HOT[template], rng, 4)
            return Action("click", x, y, template=template, ctype="menu", opens=menus[template])
        if template in HEADER_TOGGLES or template in TOOLS:
            x, y = _jit(HOT[template], rng, 4)
            ctype = "menu" if template.startswith("hdr") else "viewport"
            return Action("click", x, y, template=template, ctype=ctype)
        if template in TABS or template in WORKSPACES or template in ("tl_start", "tl_end"):
            x, y = _jit(HOT[template], rng, 4)
            return Action("click", x, y, template=template, ctype="navigation")
        if template == "tl_click":
            rect = ctx.regions.get("DOPESHEET_EDITOR:WINDOW", (300, 1540, 2100, 1590))
            x, y = _rand_in(rect, rng, 8.0)
            return Action("click", x, y, template=template, ctype="navigation")
        raise KeyError(f"unknown template {template}")

    @staticmethod
    def _make_properties(template: str, ctx: SampleContext, rng: random.Random) -> Action:
        if template in ("pr_click", "pr_drag"):
            rect = ctx.regions.get("PROPERTIES:WINDOW", (2165, 400, 2550, 1590))
            x, y = _rand_in(rect, rng, 14.0)
            if template == "pr_click":
                return Action("click", x, y, template=template, ctype="properties", opens="unknown")
            x2 = x + rng.choice((-1, 1)) * rng.uniform(30, 140)
            return Action("drag", x, y, x2, y, template=template, ctype="properties")
        row = rng.choice(tuple(OBJ_ROWS.values()))
        if template == "obj_lock":
            return Action("click", OBJ_LOCK_X + rng.uniform(-3, 3), row + rng.uniform(-3, 3),
                          template=template, ctype="properties")
        x = OBJ_FIELD_X + rng.uniform(-40, 40)
        if template == "obj_field_click":
            return Action("click", x, row + rng.uniform(-3, 3), template=template, ctype="properties",
                          opens="unknown")
        if template == "obj_field_drag":
            x2 = x + rng.choice((-1, 1)) * rng.uniform(30, 140)
            return Action("drag", x, row, x2, row, template=template, ctype="properties")
        raise KeyError(f"unknown properties template {template}")

    @staticmethod
    def _make_outliner(template: str, ctx: SampleContext, rng: random.Random) -> Action:
        row = rng.randrange(0, max(1, ctx.n_outliner_rows))
        y = OUTLINER_ROW0_Y + row * OUTLINER_ROW_H + rng.uniform(-4, 4)
        x = OUTLINER_NAME_X + rng.uniform(-40, 60)
        simple = {"ol_click": ("click", (), ""), "ol_click_ctrl": ("click", ("ctrl",), ""),
                  "ol_rclick": ("rclick", (), "ctx_outliner")}
        if template in simple:
            kind, mods, opens = simple[template]
            return Action(kind, x, y, mods=mods, template=template, ctype="outliner", opens=opens)
        if template == "ol_eye":
            return Action("click", OUTLINER_EYE_X + rng.uniform(-3, 3), y, template=template, ctype="outliner")
        if template == "ol_F2":  # rename the hovered row (text edit)
            return Action("key", x, y, key="F2", template=template, ctype="outliner", opens="rename")
        raise KeyError(f"unknown outliner template {template}")

    @staticmethod
    def _make_popup(template: str, ctx: SampleContext, rng: random.Random) -> Action:  # noqa: C901
        ax, ay = ctx.anchor
        kind = ctx.popup_kind or "unknown"
        if template in ("pp_esc", "pp_ret"):
            return Action("key", ax, ay, key="ESC" if template == "pp_esc" else "RET", template=template,
                          ctype="popup")
        if template == "pp_outside":
            x, y = _jit(VIEWPORT_EMPTY, rng, 20)
            return Action("click", x, y, template=template, ctype="popup")
        if template == "pp_confirm":
            dx, dy = _offset(rng, 20, 160)
            return Action("click", ax + dx, ay + dy, template=template, ctype="popup")
        if template == "pp_type":
            return Action("key", ax, ay, key=rng.choice(TEXT_KEYS), template=template, ctype="popup")
        if template == "pp_mode_item":
            name, (x, y) = rng.choice(sorted(MODE_MENU_ITEMS.items()))
            return Action("click", x + rng.uniform(-20, 40), y + rng.uniform(-4, 4), template=template,
                          ctype="popup", target=name)
        if template in ("pp_edit_item", "pp_object_item"):
            items, x0 = (EDIT_MENU_ITEMS, 260) if template == "pp_edit_item" else (OBJECT_MENU_ITEMS, 680)
            name, y = rng.choice(sorted(items.items()))
            return Action("click", x0 + rng.uniform(-30, 60), y + rng.uniform(-4, 4), template=template,
                          ctype="popup", target=name, opens="unknown")
        if template == "pp_pie":
            k = rng.randrange(8)
            ang = k * math.pi / 4
            return Action("click", ax + PIE_RADIUS * math.cos(ang), ay - PIE_RADIUS * math.sin(ang),
                          template=template, ctype="popup", target=f"dir{k}")
        if template == "pp_box":
            dx0, dx1, dy0, dy1 = SAFE_MENU_BOXES.get(kind, SAFE_MENU_BOXES["unknown"])
            x = min(max(ax + rng.uniform(dx0, dx1), 4), IMG_W - 4)
            y = min(max(ay + rng.uniform(dy0, dy1), 110), IMG_H - 4)
            return Action("click", x, y, template=template, ctype="popup", opens="unknown")
        raise KeyError(f"unknown popup template {template}")


def popup_anchor(a: Action) -> Tuple[float, float]:
    """Where a popup opened by ``a`` is anchored (header pulldowns open below the button)."""
    if a.template in dict(HEADER_MENUS):
        return a.x, a.y + 40
    return a.end()
