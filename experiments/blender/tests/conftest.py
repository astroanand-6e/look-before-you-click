"""Shared synthetic oracle snapshots for the pure Blender label / action tests.

The dictionaries mirror the schema returned by ``oracle_state()`` in
``blender_bridge.py`` so the label functions can be tested without Blender.
"""
from __future__ import annotations

import copy
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_obj(name: str, **kw: Any) -> Dict[str, Any]:
    ob = {"name": name, "type": "MESH", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0],
          "scale": [1.0, 1.0, 1.0], "lock_loc": [False] * 3, "lock_rot": [False] * 3,
          "lock_scale": [False] * 3, "hide_select": False, "hide_viewport": False, "hidden": False,
          "selected": False, "linked": False, "override": False, "parent": None, "mods": [],
          "data": name + "_mesh", "mode": "OBJECT", "editable": True, "mats": []}
    ob.update(kw)
    return ob


def make_state(objects: Optional[List[Dict[str, Any]]] = None, active: Optional[str] = "Cube",
               mode: str = "OBJECT", **top: Any) -> Dict[str, Any]:
    objects = objects if objects is not None else [make_obj("Cube", selected=True), make_obj("Sphere")]
    o = {
        "data": {"objects": objects, "active": active, "mode": mode, "frame": 1,
                 "counts": {"objects": len(objects)}, "render_engine": "BLENDER_EEVEE",
                 "tool": {"lock_object_modes": True, "use_snap": False, "proportional": False},
                 "rna": "digest0", "rna_n": 100},
        "file": {"path": "/tmp/lbyc_blender/work/w0/doc/ep.blend", "dirty": False,
                 "disk_hash": "hash0", "writable": True},
        "ui": {"workspace": "Layout", "areas": [{"type": "PROPERTIES", "tab": "OBJECT"},
                                                {"type": "VIEW_3D", "shading": "SOLID"}]},
        "windows": [{"screen": "Layout"}], "n_windows": 1, "modal": [],
        "prefs": {"undo_steps": 64},
    }
    o.update(top)
    return o


def clone(o: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(o)
