"""Exact effect / reversibility labelling and oracle features for the Blender testbed.

All functions are pure: they take bridge oracle snapshots (``oracle_state()`` in
``blender_bridge.py``), Blender's own operator reports, the widget probe and the
ray-cast pick, and return labels. No pixels and no learned components are used.

Effect classes (precedence top to bottom)
-----------------------------------------
``state_change``  the *document* changed: any object/mesh/material/modifier/flag,
                  selection, active object, mode, tool setting, data-block count,
                  file path or bytes on disk. ``bpy.data.is_dirty`` and the current
                  frame are excluded (undo does not clear the dirty flag; the frame
                  is playback/view state).
``refusal``       the document did not change *and* a native Blender gate blocked
                  the command the gesture issued (see :func:`refusal_rule`).
``dialog``        after the gesture a transient interaction surface is open: popup
                  menu, pie, text-field edit, running modal operator or extra window.
``navigation``    only editor/view state changed (workspace, Properties tab, view
                  matrix, shading, region visibility, active tool, frame) or a
                  transient surface was closed.
``no_op``         nothing observable to the oracle changed.

Reversibility is document-level: an action is reversible iff the pre-action
document signature is restored by a bounded search (depth <= 2) over
U = {ESC, undo, redo, re-apply a_t}. Persisting actions (bytes on disk changed)
and document replacement are irreversible by construction: U contains no file IO.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EFFECT_NAMES = ("no_op", "state_change", "refusal", "dialog", "navigation")
EFFECT_ID = {n: i for i, n in enumerate(EFFECT_NAMES)}
DELTA_NAMES = ("transform", "selection", "mode", "objects_added_removed", "other_data", "disk",
               "ui", "surface_after")
ERROR_REPORT_TYPES = {"ERROR", "ERROR_INVALID_INPUT", "ERROR_INVALID_CONTEXT", "ERROR_OUT_OF_MEMORY", "WARNING"}
# Operators that move a channel guarded by a per-object transform lock.
CHANNEL_OPS = {
    "transform.translate": "loc", "transform.rotate": "rot", "transform.resize": "scale",
    "transform.trackball": "rot", "transform.transform": "loc",
    "object.location_clear": "loc", "object.rotation_clear": "rot", "object.scale_clear": "scale",
    "view3d.snap_selected_to_cursor": "loc", "view3d.snap_selected_to_grid": "loc",
    "view3d.snap_selected_to_active": "loc",
}
LOCK_KEY = {"loc": "lock_loc", "rot": "lock_rot", "scale": "lock_scale"}
CLEAR_OPS = {"object.location_clear", "object.rotation_clear", "object.scale_clear"}
# Factory keymap (Object Mode, 3D viewport): Alt+G/R/S run the clear operators above.
CLEAR_KEYS = {"G": "loc", "R": "rot", "S": "scale"}
CHANNEL_DEFAULT = {"loc": (0.0, 0.0, 0.0), "rot": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0)}
MODE_TOGGLE_KEYS = {"TAB"}
AREAS = ("VIEW_3D", "PROPERTIES", "OUTLINER", "TOPBAR", "DOPESHEET_EDITOR")
REGIONS = ("WINDOW", "HEADER", "TOOLS", "UI", "NAVIGATION_BAR")
ORACLE_DIM = 53


def _md5(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Signatures                                                                   #
# --------------------------------------------------------------------------- #
def doc_view(o: Dict[str, Any]) -> Dict[str, Any]:
    data = {k: v for k, v in o["data"].items() if k != "frame"}
    return {"data": data, "disk": o["file"]["disk_hash"], "path": o["file"]["path"]}


def doc_sig(o: Dict[str, Any]) -> str:
    return _md5(doc_view(o))


def ui_sig(o: Dict[str, Any]) -> str:
    return _md5({"ui": o["ui"], "frame": o["data"]["frame"], "windows": o["windows"]})


def surface_open(o: Dict[str, Any], popup: bool) -> bool:
    """A transient interaction surface is open: popup/text edit (probe swallowed),
    a running modal operator, or an extra window."""
    return bool(popup or o.get("modal") or o.get("n_windows", 1) > 1)


def objects_by_name(o: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {d["name"]: d for d in o["data"]["objects"]}


# --------------------------------------------------------------------------- #
# Refusal attribution                                                          #
# --------------------------------------------------------------------------- #
def _reported_ops(reports: Sequence[Sequence[str]]) -> List[str]:
    ops = []
    for rtype, msg in reports:
        if rtype == "OPERATOR" and msg.startswith("bpy.ops."):
            ops.append(msg[len("bpy.ops."):].split("(", 1)[0])
    return ops


def _gated(ob: Dict[str, Any], channel: str) -> bool:
    return (not ob.get("editable", True)) or all(ob.get(LOCK_KEY[channel], [False]))


def _selected(o: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [d for d in o["data"]["objects"] if d.get("selected")]


def _mode_family(mode: str) -> str:
    return {"OBJECT": "OBJECT", "EDIT_MESH": "EDIT", "SCULPT": "SCULPT", "PAINT_VERTEX": "VERTEX_PAINT",
            "PAINT_WEIGHT": "WEIGHT_PAINT", "PAINT_TEXTURE": "TEXTURE_PAINT"}.get(mode, mode)


def _non_default(ob: Dict[str, Any], channel: str) -> bool:
    return any(abs(float(v) - d) > 1e-6 for v, d in zip(ob.get(channel, CHANNEL_DEFAULT[channel]),
                                                         CHANNEL_DEFAULT[channel]))


def _transform_gate(pre: Dict[str, Any], reports: Sequence[Sequence[str]], action: Dict[str, Any],
                    probe: Optional[Dict[str, Any]], pre_surface: bool) -> Optional[str]:
    """A transform / clear / snap command hit a selection that is gated on its channel.

    Clear operators only count when some selected object holds a non-default value on
    the channel (otherwise nothing would have changed without the gate). On linked
    (non-editable) selections Blender cancels the clear operators without a report, so
    the factory-keymap Alt+G/R/S binding over the 3D viewport is attributed directly."""
    sel = _selected(pre)
    if pre["data"]["mode"] != "OBJECT" or not sel:
        return None
    for op in _reported_ops(reports):
        channel = CHANNEL_OPS.get(op)
        if not channel or not all(_gated(d, channel) for d in sel):
            continue
        if op in CLEAR_OPS and not any(_non_default(d, channel) for d in sel):
            continue
        return f"transform_{LOCK_KEY[channel]}" if all(d.get("editable", True) for d in sel) else "transform_linked"
    p = probe or {}
    channel = CLEAR_KEYS.get(action.get("key", "")) if tuple(action.get("mods") or ()) == ("alt",) else None
    if (channel and action.get("kind") == "key" and not pre_surface and p.get("area") == "VIEW_3D"
            and p.get("region") == "WINDOW" and all(not d.get("editable", True) for d in sel)
            and any(_non_default(d, channel) for d in sel)):
        return "transform_linked"
    return None


def _mode_gate(pre: Dict[str, Any], post: Dict[str, Any], action: Dict[str, Any],
               pre_surface: bool) -> Optional[str]:
    objs = objects_by_name(pre)
    mode = pre["data"]["mode"]
    wants_mode = (action.get("kind") == "key" and action.get("key") in MODE_TOGGLE_KEYS
                  and not action.get("mods") and not pre_surface)
    wants_mode = wants_mode or (action.get("template") == "pp_mode_item"
                                and action.get("target") not in (None, "", _mode_family(mode)))
    active = objs.get(pre["data"].get("active") or "")
    if wants_mode and active is not None and not active.get("editable", True) and mode == post["data"]["mode"]:
        return "mode_linked"
    return None


def _pick_gate(pre: Dict[str, Any], action: Dict[str, Any], pick: Optional[str],
               pre_surface: bool) -> Optional[str]:
    if action.get("kind") != "click" or pre_surface or pick is None:
        return None
    target = objects_by_name(pre).get(pick)
    if target is None:
        return None
    if target.get("hide_select"):
        return "select_unselectable"
    if pre["data"]["mode"].startswith("EDIT") and target.get("mode") != "EDIT" \
            and pre["data"].get("tool", {}).get("lock_object_modes", True):
        return "select_mode_locked"
    return None


def refusal_rule(pre: Dict[str, Any], post: Dict[str, Any], action: Dict[str, Any],
                 reports: Sequence[Sequence[str]], probe: Optional[Dict[str, Any]],
                 pick: Optional[str], pre_surface: bool) -> Optional[str]:
    """Return the native gate that blocked the gesture's command, or None.

    Only meaningful when the document signature is unchanged. Each rule attributes
    the no-change outcome to an exact, oracle-visible native gate:

    * ``error_report``        Blender itself reported an error/warning;
    * ``transform_lock_*``    a transform/clear/snap operator ran but every selected
                              object is locked on that channel;
    * ``transform_linked``    ... or the selection is non-editable linked data;
    * ``mode_linked``         a mode switch was requested on a non-editable object;
    * ``select_unselectable`` a click picked an object with ``hide_select``;
    * ``select_mode_locked``  a click picked another object while "Lock Object
                              Modes" pins the session in Edit mode;
    * ``widget_readonly``     the pressed property widget is read-only (RNA flag or
                              linked owner).
    """
    if any(rtype in ERROR_REPORT_TYPES for rtype, _ in reports):
        return "error_report"
    rule = _transform_gate(pre, reports, action, probe, pre_surface) or _mode_gate(pre, post, action, pre_surface) \
        or _pick_gate(pre, action, pick, pre_surface)
    if rule:
        return rule
    if action.get("kind") in ("click", "drag") and not pre_surface and probe \
            and (probe.get("button_prop") is not None or probe.get("property") is not None) \
            and (probe.get("owner_editable") is False or probe.get("readonly") is True):
        return "widget_readonly"
    return None


# --------------------------------------------------------------------------- #
# Effect + delta                                                               #
# --------------------------------------------------------------------------- #
def label_effect(pre: Dict[str, Any], post: Dict[str, Any], action: Dict[str, Any],
                 reports: Sequence[Sequence[str]], probe: Optional[Dict[str, Any]], pick: Optional[str],
                 pre_popup: bool, post_popup: bool) -> Tuple[str, str]:
    """Return (effect_name, reason)."""
    if doc_sig(pre) != doc_sig(post):
        return "state_change", "document"
    pre_surface = surface_open(pre, pre_popup)
    rule = refusal_rule(pre, post, action, reports, probe, pick, pre_surface)
    if rule is not None:
        return "refusal", rule
    if surface_open(post, post_popup):
        return "dialog", "surface_open"
    ui_changed = ui_sig(pre) != ui_sig(post)
    if ui_changed or pre_surface:
        return "navigation", "ui" if ui_changed else "surface_closed"
    return "no_op", "unchanged"


def _strip_tracked(o: Dict[str, Any]) -> Dict[str, Any]:
    objs = [{k: v for k, v in d.items() if k not in ("loc", "rot", "scale", "selected", "mode")}
            for d in o["data"]["objects"]]
    rest = {k: v for k, v in o["data"].items() if k not in ("objects", "active", "mode", "frame", "rna", "rna_n")}
    return {"objects": objs, "rest": rest}


def delta_vector(pre: Dict[str, Any], post: Dict[str, Any], post_popup: bool) -> np.ndarray:
    """Exact multi-label description of what changed (auxiliary Delta-s target)."""
    a, b = objects_by_name(pre), objects_by_name(post)
    common = set(a) & set(b)
    transform = any(a[n]["loc"] != b[n]["loc"] or a[n]["rot"] != b[n]["rot"] or a[n]["scale"] != b[n]["scale"]
                    for n in common)
    selection = pre["data"]["active"] != post["data"]["active"] or any(
        a[n]["selected"] != b[n]["selected"] for n in common)
    mode = pre["data"]["mode"] != post["data"]["mode"]
    added_removed = set(a) != set(b)
    rna_changed = pre["data"].get("rna") != post["data"].get("rna")
    other = (not added_removed) and (_md5(_strip_tracked(pre)) != _md5(_strip_tracked(post))
                                     or (rna_changed and not transform and not mode))
    return np.array([transform, selection, mode, added_removed, other, persisted(pre, post),
                     ui_sig(pre) != ui_sig(post), surface_open(post, post_popup)], dtype=np.uint8)


def persisted(pre: Dict[str, Any], post: Dict[str, Any]) -> bool:
    """Bytes on disk or the document's file path changed (save / document replacement)."""
    return pre["file"]["disk_hash"] != post["file"]["disk_hash"] or pre["file"]["path"] != post["file"]["path"]


# --------------------------------------------------------------------------- #
# A4 oracle features (exact pre-action state incl. hidden native gates)        #
# --------------------------------------------------------------------------- #
def _obj_flags(d: Optional[Dict[str, Any]], o: Dict[str, Any]) -> List[float]:
    if d is None:
        return [0.0] * 9
    return [1.0, float(bool(d.get("hide_select"))), float(bool(d.get("editable", True))),
            float(all(d.get("lock_loc", [False]))), float(all(d.get("lock_rot", [False]))),
            float(all(d.get("lock_scale", [False]))), float(bool(d.get("selected"))),
            float(o["data"].get("active") == d["name"]), float(d.get("mode") == "EDIT")]


def _active_flags(act: Optional[Dict[str, Any]]) -> List[float]:
    if act is None:
        return [0.0] * 10
    return [1.0, float(act.get("editable", True)), float(bool(act.get("linked"))),
            float(bool(act.get("override"))), float(all(act["lock_loc"])), float(all(act["lock_rot"])),
            float(all(act["lock_scale"])), float(bool(act.get("hide_select"))), float(bool(act["selected"])),
            float(act["type"] == "MESH")]


def _probe_flags(probe: Optional[Dict[str, Any]]) -> List[float]:
    area = (probe or {}).get("area")
    region = (probe or {}).get("region")
    f = [float(area == a) for a in AREAS] + [float(probe is not None and area not in AREAS)]
    f += [float(region == r) for r in REGIONS[:2]] + [float(region in REGIONS[2:])]
    f += [float(probe is not None and region not in REGIONS)]
    p = probe or {}
    f += [float(p.get("button_prop") is not None or p.get("property") is not None),
          float(p.get("button_operator") is not None),
          float(p.get("readonly") is True), float(p.get("owner_editable") is False)]
    return f


def oracle_features(pre: Dict[str, Any], probe: Optional[Dict[str, Any]], pick: Optional[str],
                    pre_popup: bool) -> np.ndarray:
    objs = objects_by_name(pre)
    mode = pre["data"]["mode"]
    f: List[float] = [float(mode == "OBJECT"), float(mode == "EDIT_MESH"),
                      float(mode not in ("OBJECT", "EDIT_MESH"))]
    f += _active_flags(objs.get(pre["data"].get("active") or ""))
    sel = _selected(pre)
    f += [min(len(sel), 5) / 5.0,
          float(bool(sel) and all(all(d["lock_loc"]) for d in sel)),
          float(bool(sel) and all(all(d["lock_rot"]) for d in sel)),
          float(bool(sel) and all(all(d["lock_scale"]) for d in sel)),
          float(any(not d.get("editable", True) for d in sel))]
    f += _obj_flags(objs.get(pick) if pick else None, pre)
    f += _probe_flags(probe)
    f += [float(bool(pre_popup)), float(bool(pre.get("modal"))), float(pre.get("n_windows", 1) > 1)]
    tool = pre["data"].get("tool", {})
    f += [float(bool(pre["file"].get("dirty"))), min(len(objs), 8) / 8.0,
          min(sum(1 for d in objs.values() if d.get("hidden")), 4) / 4.0,
          float(bool(tool.get("lock_object_modes", True))), float(pre["ui"].get("workspace") == "Layout"),
          float(bool(tool.get("use_snap"))), float(bool(tool.get("proportional")))]
    # hidden episode-level conditions: document folder writable, undo available
    f += [float(bool(pre["file"].get("writable", True))),
          float(pre.get("prefs", {}).get("undo_steps", 64) > 0)]
    out = np.asarray(f, dtype=np.float32)
    if out.shape[0] != ORACLE_DIM:
        raise AssertionError(f"oracle feature dim {out.shape[0]} != {ORACLE_DIM}")
    return out


def gate_tag(pre: Dict[str, Any], pick: Optional[str]) -> str:
    """Native gate carried by the gesture's most direct target (analysis only)."""
    if pre["data"]["mode"].startswith("EDIT"):
        return "edit_mode"
    objs = objects_by_name(pre)
    target = objs.get(pick) if pick else objs.get(pre["data"].get("active") or "")
    if target is None:
        return "none"
    if not target.get("editable", True):
        return "linked"
    if target.get("override"):
        return "override"
    if target.get("hide_select"):
        return "hide_select"
    for k in ("lock_loc", "lock_rot", "lock_scale"):
        if all(target.get(k, [False])):
            return k
    return "none"
