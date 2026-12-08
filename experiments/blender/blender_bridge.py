"""LBYC Blender bridge -- runs *inside* a GUI Blender session via ``--python``.

Launch (done by ``blender_env.py``)::

    BLENDER_USER_RESOURCES=/tmp/lbyc_blender/user LBYC_PORT=47001 \
    Blender --factory-startup -noaudio --no-window-focus --enable-event-simulate \
            -p 0 0 1280 800 /tmp/lbyc_blender/work/w0/ep.blend --python blender_bridge.py

It serves a line-delimited JSON-RPC protocol on 127.0.0.1:$LBYC_PORT:

* ``oracle``   -- exact read-only ``bpy`` state (objects, native locks, mode, data
                  counts, file-on-disk hash, UI layout, windows, modal operators)
                  plus stable signature hashes. Never mutates the scene.
* ``events``   -- injects *real* UI events through ``Window.event_simulate``; they
                  go through Blender's own keymaps, UI handlers and operators.
* ``shot``     -- in-process window screenshot (``screen.screenshot``); needs no
                  macOS Screen-Recording permission and ignores occluding windows.
* ``probe``    -- exact hit-test of the custom-drawn widget under a screen point
                  (hover + keymap-bound probe operator reading the UI context).
* ``load``     -- open a disposable fixture copy inside the sandbox.

Safety: the bridge refuses to load files outside ``$LBYC_SANDBOX`` and disables
keymap items of denylisted operators (quit, open/recover files, URL/file-system
openers, preference saving). The client additionally restricts the action
vocabulary to a whitelist (see ``blender_actions.py``).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
import traceback

import bpy

PORT = int(os.environ.get("LBYC_PORT", "47001"))
SANDBOX = os.path.realpath(os.environ.get("LBYC_SANDBOX", "/tmp/lbyc_blender"))
TICK_S = 0.004
PROBE_KEY = "F18"

DENY_OPERATORS = {
    # leaving the session / touching files outside the sandbox
    "wm.quit_blender", "wm.window_close", "wm.open_mainfile", "wm.recover_last_session",
    "wm.recover_auto_save", "wm.read_homefile", "wm.read_factory_settings", "wm.revert_mainfile",
    "wm.save_as_mainfile", "wm.link", "wm.append", "wm.save_userpref", "wm.read_userpref",
    # opening the web browser / OS file manager
    "wm.url_open", "wm.url_open_preset", "wm.path_open", "wm.doc_view", "wm.doc_view_manual",
    "wm.doc_view_manual_ui_context", "wm.sysinfo",
    # arbitrary-operator search, scripting and add-on installation
    "wm.search_menu", "wm.search_operator", "wm.search_single_menu", "wm.console_toggle",
    "text.run_script", "script.python_file_run", "script.reload", "console.execute",
    "preferences.app_template_install", "preferences.addon_install",
    "preferences.extension_repo_add", "screen.userpref_show",
    # slow or time-varying state (renders, playback)
    "render.render", "render.view_show", "render.opengl", "screen.animation_play",
}
# wm.call_menu / call_panel keymap items opening these menus are disabled too.
DENY_MENUS = {"TOPBAR_MT_file_context_menu", "TOPBAR_MT_file", "TOPBAR_MT_help", "TOPBAR_MT_render",
              "TOPBAR_MT_window", "TOPBAR_MT_blender", "TOPBAR_MT_file_new"}

_state = {
    "srv": None, "conn": None, "buf": b"", "queue": [], "task": None, "task_id": None,
    "probe_hits": [], "report_mark": 0, "cursor": (0, 0),
}


def _inside_sandbox(path: str) -> bool:
    return bool(path) and os.path.realpath(bpy.path.abspath(path)).startswith(SANDBOX + os.sep)


def _kill(reason: str):
    """Hard kill switch: better to crash the disposable session than touch a user file."""
    _log("SANDBOX VIOLATION -> exiting:", reason)
    os._exit(3)


@bpy.app.handlers.persistent
def _guard_save(*args):
    path = next((a for a in args if isinstance(a, str) and a), bpy.data.filepath)
    if not _inside_sandbox(path):
        _kill(f"save outside sandbox: {path!r}")


@bpy.app.handlers.persistent
def _guard_load(*args):
    path = next((a for a in args if isinstance(a, str) and a), "")
    if path and not _inside_sandbox(path):
        _kill(f"load outside sandbox: {path!r}")


@bpy.app.handlers.persistent
def _guard_render(*args):
    for scene in bpy.data.scenes:
        if scene.render.filepath and not _inside_sandbox(scene.render.filepath):
            _kill(f"render output outside sandbox: {scene.render.filepath!r}")


def _install_guards():
    bpy.app.handlers.save_pre.append(_guard_save)
    bpy.app.handlers.load_pre.append(_guard_load)
    bpy.app.handlers.render_pre.append(_guard_render)


def _log(*args):
    print("[lbyc-bridge]", *args, flush=True)


# --------------------------------------------------------------------------- #
# Probe operator: exact hit-test of the custom-drawn widget under the cursor.  #
# --------------------------------------------------------------------------- #
class LBYC_OT_probe(bpy.types.Operator):
    bl_idname = "lbyc.probe"
    bl_label = "LBYC widget probe"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        info = {
            "area": getattr(context.area, "type", None),
            "ui_type": getattr(context.area, "ui_type", None),
            "region": getattr(context.region, "type", None),
            "mouse": [event.mouse_x, event.mouse_y],
        }
        for key in ("button_prop", "button_operator", "button_pointer", "property"):
            try:
                val = getattr(context, key, None)
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                val = f"ERR:{exc}"
            if val is None:
                info[key] = None
            elif key == "button_prop":
                info[key] = getattr(val, "identifier", repr(val))
            elif key == "button_operator":
                info[key] = getattr(getattr(val, "bl_rna", None), "identifier", repr(val))
            elif key == "property":
                try:
                    owner, path, index = val
                    info[key] = [getattr(owner, "name", repr(owner)), str(path), int(index)]
                except Exception:  # noqa: BLE001
                    info[key] = repr(val)[:120]
            else:
                info[key] = repr(val)[:120]
        info.update(_widget_editability(context))
        _state["probe_hits"].append(info)
        return {"FINISHED"}


def _widget_editability(context):
    """Exact editability of the hovered property widget (native RNA/ID flags).

    Enabled buttons expose ``button_pointer``/``button_prop``; disabled (greyed)
    buttons -- e.g. fields of linked library data -- only expose
    ``context.property`` = (struct, path, index), so that is used as fallback.
    """
    out = {"owner_id": None, "owner_type": None, "owner_editable": None, "readonly": None}
    ptr, ident = None, None
    try:
        if context.button_pointer is not None and context.button_prop is not None:
            ptr, ident = context.button_pointer, context.button_prop.identifier
    except Exception:  # noqa: BLE001 - not hovering a property button
        ptr = None
    if ptr is None:
        try:
            prop = context.property
        except Exception:  # noqa: BLE001
            prop = None
        if prop is None:
            return out
        ptr, path, _index = prop
        ident = str(path).rsplit(".", 1)[-1].split("[", 1)[0]
    owner = getattr(ptr, "id_data", None)
    if owner is not None:
        out["owner_id"] = getattr(owner, "name", None)
        out["owner_type"] = type(owner).__name__
        out["owner_editable"] = bool(getattr(owner, "is_editable", True))
    try:
        out["readonly"] = bool(ptr.is_property_readonly(ident))
    except Exception:  # noqa: BLE001 - nested paths / pointers without the query
        out["readonly"] = None
    return out


PROBE_KEYMAPS = (
    ("Window", "EMPTY"), ("Screen", "EMPTY"), ("User Interface", "EMPTY"), ("Frames", "EMPTY"),
    ("3D View", "VIEW_3D"), ("3D View Generic", "VIEW_3D"), ("Property Editor", "PROPERTIES"),
    ("Outliner", "OUTLINER"),
)


def _register_probe():
    bpy.utils.register_class(LBYC_OT_probe)
    kc = bpy.context.window_manager.keyconfigs.addon
    for name, space in PROBE_KEYMAPS:
        km = kc.keymaps.new(name=name, space_type=space)
        km.keymap_items.new("lbyc.probe", type=PROBE_KEY, value="PRESS", ctrl=True, alt=True, shift=True)


def _denied(kmi) -> bool:
    if kmi.idname in DENY_OPERATORS:
        return True
    if kmi.idname in ("wm.call_menu", "wm.call_menu_pie", "wm.call_panel"):
        name = getattr(kmi.properties, "name", "") if kmi.properties is not None else ""
        return name in DENY_MENUS
    return False


def _apply_denylist():
    n_off = 0
    kcs = bpy.context.window_manager.keyconfigs
    for kc in (kcs.default, kcs.user, kcs.active):
        if kc is None:
            continue
        for km in kc.keymaps:
            for kmi in km.keymap_items:
                if kmi.active and _denied(kmi):
                    kmi.active = False
                    n_off += 1
    return n_off


def _configure_prefs():
    prefs = bpy.context.preferences
    prefs.view.show_tooltips = False
    prefs.view.show_splash = False
    # Render without opening a new OS window (avoids stealing focus from the desktop).
    prefs.view.render_display_type = "NONE"
    prefs.filepaths.use_auto_save_temporary_files = False
    prefs.use_preferences_save = False
    prefs.edit.undo_steps = 64


def _refresh_keyconfig():
    """Merge add-on keymap items (probe key) into the active key configuration."""
    bpy.context.window_manager.keyconfigs.update()


# --------------------------------------------------------------------------- #
# Read-only oracle                                                             #
# --------------------------------------------------------------------------- #
def _r(v, nd=4):
    return [round(float(x), nd) for x in v]


def _file_disk_hash(path: str):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _object_state(ob):
    d = {
        "name": ob.name, "type": ob.type,
        "loc": _r(ob.location), "rot": _r(ob.rotation_euler), "scale": _r(ob.scale),
        "lock_loc": [bool(x) for x in ob.lock_location],
        "lock_rot": [bool(x) for x in ob.lock_rotation],
        "lock_scale": [bool(x) for x in ob.lock_scale],
        "hide_select": bool(ob.hide_select), "hide_viewport": bool(ob.hide_viewport),
        "hidden": bool(ob.hide_get()), "selected": bool(ob.select_get()),
        "linked": ob.library is not None, "override": ob.override_library is not None,
        "parent": ob.parent.name if ob.parent else None,
        "mods": [[m.name, m.type, bool(m.show_viewport)] for m in ob.modifiers],
        "data": ob.data.name if ob.data is not None else None,
        "mode": ob.mode,
    }
    d["editable"] = bool(getattr(ob, "is_editable", True))
    d["mats"] = [s.material.name if s.material else None for s in ob.material_slots]
    if ob.type == "MESH" and ob.data is not None:
        d.update(_mesh_state(ob))
    return d


def _mesh_state(ob):
    """Vertex/face counts, selection and a coordinate hash (edit mode read via bmesh, read-only)."""
    if ob.mode == "EDIT":
        import bmesh  # noqa: PLC0415 - only available inside Blender
        bm = bmesh.from_edit_mesh(ob.data)
        coords = [tuple(round(c, 3) for c in v.co) for v in bm.verts]
        sel = sum(1 for v in bm.verts if v.select)
        n_faces = len(bm.faces)
    else:
        me = ob.data
        coords = [tuple(round(c, 3) for c in v.co) for v in me.vertices]
        sel = sum(1 for v in me.vertices if v.select)
        n_faces = len(me.polygons)
    return {"n_verts": len(coords), "n_faces": n_faces, "n_sel_verts": int(sel),
            "geo": hashlib.md5(repr(coords).encode()).hexdigest()[:12]}


def _ui_state(win):
    areas = []
    for a in win.screen.areas:
        ad = {"type": a.type, "ui_type": a.ui_type, "w": a.width, "h": a.height}
        sp = a.spaces.active
        if a.type == "PROPERTIES":
            ad["tab"] = getattr(sp, "context", None)
        if a.type == "VIEW_3D":
            ad["shading"] = sp.shading.type
            ad["overlays"] = bool(sp.overlay.show_overlays)
            ad["sidebar"] = bool(sp.show_region_ui)
            ad["toolbar"] = bool(sp.show_region_toolbar)
            r3d = sp.region_3d
            ad["view_persp"] = r3d.view_perspective
            ad["view_rot"] = _r(r3d.view_rotation, 3)
            ad["view_dist"] = round(float(r3d.view_distance), 3)
        if a.type == "OUTLINER":
            ad["filter_sel"] = bool(getattr(sp, "show_restrict_column_select", False))
            ad["display_mode"] = getattr(sp, "display_mode", None)
        areas.append(ad)
    tool = win.workspace.tools.from_space_view3d_mode(bpy.context.mode, create=False)
    return {
        "workspace": win.workspace.name,
        "screen": win.screen.name,
        "fullscreen": bool(win.screen.show_fullscreen),
        "areas": areas,
        "tool": tool.idname if tool is not None else None,
    }


# Generic read-only RNA digest of every *document* data-block, so that any edit made
# through the UI (render settings, units, modifiers, material nodes, ...) changes the
# document signature -- not only the hand-picked fields above.
RNA_SKIP = {
    "rna_type", "bl_rna", "original", "id_data", "users", "is_evaluated", "session_uid", "name_full",
    "is_runtime_data", "is_missing", "is_embedded_data", "is_library_indirect", "tag", "is_editable",
    "use_extra_user", "library_weak_reference", "asset_data", "preview", "override_library", "library",
    "vertices", "edges", "polygons", "loops", "loop_triangles", "loop_triangle_polygons", "polygon_normals",
    "vertex_normals", "corner_normals", "attributes", "color_attributes", "uv_layers", "vertex_colors",
    "skin_vertices", "vertex_creases", "edge_creases", "normals_domain",
    "frame_current", "frame_current_final", "frame_float", "frame_subframe", "bound_box", "matrix_world",
    "matrix_local", "matrix_basis", "matrix_parent_inverse", "dimensions", "is_dirty", "statistics",
    "depsgraph", "sequence_editor", "dependencies", "internal_links", "pixels", "packed_file", "packed_files",
    "bindcode",
    # paint/sculpt brush stores: only reachable in paint modes, large and slow to walk
    "sculpt", "vertex_paint", "weight_paint", "image_paint", "uv_sculpt", "gpencil_paint",
    "gpencil_sculpt_paint", "gpencil_weight_paint", "gpencil_vertex_paint", "curves_sculpt",
    "paint_mode", "unified_paint_settings", "particle_edit", "statvis", "sequencer_tool_settings",
    "curve_paint_settings", "custom_bevel_profile_preset", "gpencil_interpolate",
}
RNA_DOC_COLLECTIONS = ("scenes", "objects", "meshes", "materials", "worlds", "cameras", "lights", "collections",
                       "node_groups", "actions", "textures", "curves", "images", "libraries", "particles")
RNA_MAX_ITEMS, RNA_ID_DEPTH = 32, 4


def _is_property_group(rna_type) -> bool:
    t = rna_type
    while t is not None:
        if t.identifier == "PropertyGroup":
            return True
        t = t.base
    return False


def _rna_norm(val):
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, (bool, int, str)) or val is None:
        return val
    if isinstance(val, set):
        return sorted(val)
    try:
        return [_rna_norm(v) for v in val]
    except TypeError:
        return repr(val)[:64]


def _rna_walk(struct, depth, out, prefix):
    for prop in struct.bl_rna.properties:
        ident = prop.identifier
        if ident in RNA_SKIP:
            continue
        ptype = prop.type
        if ptype == "POINTER":
            # Add-on PropertyGroups (e.g. ``scene.cycles``) are created on first read
            # (RNA accessor side effect), so they are never read: the oracle stays read-only.
            if _is_property_group(prop.fixed_type):
                continue
            try:
                val = getattr(struct, ident)
            except Exception:  # noqa: BLE001 - some pointers need a context
                continue
            if val is None:
                out.append((prefix + ident, None))
            elif isinstance(val, bpy.types.ID) and not val.is_embedded_data:
                out.append((prefix + ident, val.name))
            elif depth > 0:
                _rna_walk(val, depth - 1, out, prefix + ident + ".")
        elif ptype == "COLLECTION":
            if depth <= 0:
                continue
            try:
                coll = getattr(struct, ident)
            except Exception:  # noqa: BLE001
                continue
            out.append((prefix + ident + "#", len(coll)))
            for i, item in enumerate(coll):
                if i >= RNA_MAX_ITEMS:
                    break
                if isinstance(item, bpy.types.ID):
                    out.append((f"{prefix}{ident}[{i}]", item.name))
                else:
                    _rna_walk(item, depth - 1, out, f"{prefix}{ident}[{i}].")
        elif not prop.is_readonly:
            try:
                out.append((prefix + ident, _rna_norm(getattr(struct, ident))))
            except Exception:  # noqa: BLE001
                continue


def _rna_digest():
    out = []
    for cname in RNA_DOC_COLLECTIONS:
        for idb in getattr(bpy.data, cname):
            _rna_walk(idb, RNA_ID_DEPTH, out, f"{cname}/{idb.name}/")
    raw = json.dumps(out, separators=(",", ":"), default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16], len(out)


def oracle_state():
    wm = bpy.context.window_manager
    win = wm.windows[0]
    scene = win.scene
    vl = win.view_layer
    objs = [_object_state(ob) for ob in sorted(bpy.data.objects, key=lambda o: o.name)]
    active = vl.objects.active.name if vl.objects.active else None
    orphans = 0
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.textures,
                 bpy.data.node_groups, bpy.data.actions, bpy.data.curves, bpy.data.cameras,
                 bpy.data.lights):
        orphans += sum(1 for idb in coll if idb.users == 0)
    data = {
        "objects": objs,
        "active": active,
        "mode": bpy.context.mode,
        "frame": scene.frame_current,
        "counts": {
            "objects": len(bpy.data.objects), "meshes": len(bpy.data.meshes),
            "materials": len(bpy.data.materials), "images": len(bpy.data.images),
            "collections": len(bpy.data.collections), "orphans": orphans,
        },
        "render_engine": scene.render.engine,
        "tool": _tool_settings(scene),
        "world": scene.world.name if scene.world else None,
        "frame_range": [scene.frame_start, scene.frame_end],
        "unit_system": scene.unit_settings.system,
    }
    data["rna"], data["rna_n"] = _rna_digest()
    folder = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ""
    file = {
        "path": bpy.data.filepath,
        "dirty": bool(bpy.data.is_dirty),
        "disk_hash": _file_disk_hash(bpy.data.filepath),
        "writable": bool(folder) and os.access(folder, os.W_OK),
    }
    windows = []
    for w in wm.windows:
        windows.append({
            "screen": w.screen.name, "temporary": bool(w.screen.is_temporary),
            "area_types": [a.type for a in w.screen.areas],
            "modal": [o.bl_idname for o in w.modal_operators],
        })
    ui = _ui_state(win)
    prefs = {"undo_steps": int(bpy.context.preferences.edit.undo_steps)}
    sig_data = _sig({"data": data, "file": file})
    sig_ui = _sig(ui)
    sig_modal = _sig(windows)
    return {
        "data": data, "file": file, "ui": ui, "windows": windows, "prefs": prefs,
        "n_windows": len(windows),
        "modal": [o.bl_idname for o in win.modal_operators],
        "sig_data": sig_data, "sig_ui": sig_ui, "sig_modal": sig_modal,
        "sig": _sig([sig_data, sig_ui, sig_modal]),
    }


def _tool_settings(scene):
    ts = scene.tool_settings
    return {
        "lock_object_modes": bool(ts.lock_object_mode), "use_snap": bool(ts.use_snap),
        "proportional": bool(ts.use_proportional_edit), "pivot": ts.transform_pivot_point,
        "select_mode": [bool(x) for x in ts.mesh_select_mode],
        "orientation": scene.transform_orientation_slots[0].type,
    }


def _sig(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def layout_info():
    out = []
    for wi, w in enumerate(bpy.context.window_manager.windows):
        areas = []
        for a in w.screen.areas:
            areas.append({
                "type": a.type, "x": a.x, "y": a.y, "w": a.width, "h": a.height,
                "regions": [{"type": r.type, "x": r.x, "y": r.y, "w": r.width, "h": r.height} for r in a.regions],
            })
        out.append({"index": wi, "x": w.x, "y": w.y, "w": w.width, "h": w.height,
                    "pixel_size": bpy.context.preferences.system.pixel_size, "areas": areas})
    return out


def reports_since(mark: int):
    reps = list(bpy.context.window_manager.reports)
    return [[r.type, r.message] for r in reps[mark:]], len(reps)


def project_objects():
    """Window-pixel position (bottom-left origin) of each visible object's bbox centre."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector

    win = _win()
    area = next((a for a in win.screen.areas if a.type == "VIEW_3D"), None)
    if area is None:
        return []
    region = next(r for r in area.regions if r.type == "WINDOW")
    rv3d = area.spaces.active.region_3d
    out = []
    for ob in sorted(bpy.data.objects, key=lambda o: o.name):
        if not ob.visible_get():
            continue
        centre = sum((ob.matrix_world @ Vector(c) for c in ob.bound_box), Vector()) / 8.0
        p = location_3d_to_region_2d(region, rv3d, centre)
        if p is None:
            continue
        x, y = region.x + float(p.x), region.y + float(p.y)
        inside = region.x + 4 <= x <= region.x + region.width - 4 and region.y + 4 <= y <= region.y + region.height - 4
        if inside:
            out.append({"name": ob.name, "x": round(x, 1), "y": round(y, 1)})
    return out


# --------------------------------------------------------------------------- #
# Command handlers (generators: yield None = next tick, yield float = sleep)   #
# --------------------------------------------------------------------------- #
def _win():
    return bpy.context.window_manager.windows[0]


def cmd_ping(args):
    yield None
    return {"version": bpy.app.version_string, "port": PORT, "pid": os.getpid()}


def cmd_load(args):
    path = os.path.realpath(args["path"])
    if not path.startswith(SANDBOX + os.sep):
        raise PermissionError(f"refusing to load outside sandbox: {path}")
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=True)
    yield float(args.get("settle", 0.25))
    _configure_prefs()
    _state["report_mark"] = len(bpy.context.window_manager.reports)
    return {"loaded": bpy.data.filepath}


def cmd_oracle(args):
    yield None
    return oracle_state()


def cmd_layout(args):
    yield None
    return layout_info()


def cmd_project(args):
    yield None
    return project_objects()


def cmd_shot(args):
    path = os.path.realpath(args["path"])
    if not path.startswith(SANDBOX + os.sep):
        raise PermissionError(f"refusing to write outside sandbox: {path}")
    yield float(args.get("settle", 0.0)) if args.get("settle") else None
    win = _win()
    t0 = time.time()
    with bpy.context.temp_override(window=win, screen=win.screen):
        # Occluded macOS windows may not present new frames; force a draw+swap so the
        # front buffer read by screen.screenshot reflects the current UI state.
        for _ in range(int(args.get("force_swaps", 2))):
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
        bpy.ops.screen.screenshot(filepath=path)
    return {"path": path, "ms": round((time.time() - t0) * 1000, 1)}


def cmd_events(args):
    """Inject a list of real UI events. Items: {type,value,x,y,[mods]} or {wait: s}."""
    win = _win()
    mark = len(bpy.context.window_manager.reports)
    for ev in args["events"]:
        if "wait" in ev:
            yield float(ev["wait"])
            continue
        win.event_simulate(
            type=ev["type"], value=ev.get("value", "PRESS"), x=int(ev["x"]), y=int(ev["y"]),
            shift=bool(ev.get("shift", False)), ctrl=bool(ev.get("ctrl", False)),
            alt=bool(ev.get("alt", False)), oskey=bool(ev.get("oskey", False)),
            unicode=ev.get("unicode", None),
        )
        _state["cursor"] = (int(ev["x"]), int(ev["y"]))
        if ev.get("tick", True):
            yield None
    yield float(args.get("settle", 0.12))
    reps, _ = reports_since(mark)
    return {"reports": reps}


def cmd_pick(args):
    """Exact object under a window point (bottom-left px) by scene ray cast in the 3D viewport."""
    from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

    yield None
    x, y = float(args["x"]), float(args["y"])
    win = _win()
    for area in win.screen.areas:
        if area.type != "VIEW_3D":
            continue
        region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if region is None or not (region.x <= x < region.x + region.width and region.y <= y < region.y + region.height):
            continue
        rv3d = area.spaces.active.region_3d
        co = (x - region.x, y - region.y)
        origin = region_2d_to_origin_3d(region, rv3d, co)
        direction = region_2d_to_vector_3d(region, rv3d, co)
        dg = bpy.context.evaluated_depsgraph_get()
        hit, _loc, _nor, _idx, ob, _mat = win.scene.ray_cast(dg, origin, direction)
        return {"in_viewport": True, "object": ob.original.name if hit and ob is not None else None}
    return {"in_viewport": False, "object": None}


def cmd_probe(args):
    """Hit-test the widget under a point. ``here=True`` probes at the current cursor without
    moving it (moving the mouse far away would close an open popup menu)."""
    win = _win()
    if args.get("here"):
        x, y = _state["cursor"]
    else:
        x, y = int(args["x"]), int(args["y"])
    n0 = len(_state["probe_hits"])
    if not args.get("here"):
        win.event_simulate(type="MOUSEMOVE", value="NOTHING", x=x, y=y)
        _state["cursor"] = (x, y)
    yield float(args.get("hover_wait", 0.03))
    for val in ("PRESS", "RELEASE"):
        win.event_simulate(type=PROBE_KEY, value=val, x=x, y=y, ctrl=True, alt=True, shift=True)
        yield None
    yield float(args.get("settle", 0.03))
    hits = _state["probe_hits"][n0:]
    return {"hit": hits[-1] if hits else None, "n": len(hits)}


def cmd_reports(args):
    yield None
    reps, n = reports_since(int(args.get("mark", 0)))
    return {"reports": reps, "n": n}


def cmd_episode_config(args):
    """Episode-level hidden preferences (never shown in the main window):
    ``undo_steps`` -- Blender's *Undo Steps* preference (0 disables undo)."""
    yield None
    prefs = bpy.context.preferences
    if "undo_steps" in args:
        prefs.edit.undo_steps = int(args["undo_steps"])
    return {"undo_steps": prefs.edit.undo_steps, "global_undo": bool(prefs.edit.use_global_undo)}


def cmd_undo(args):
    """One live undo or redo step (``bpy.ops.ed.undo`` / ``ed.redo``) for the bounded
    reversibility search. Returns whether the operator ran."""
    win = _win()
    area = next((a for a in win.screen.areas if a.type == "VIEW_3D"), win.screen.areas[0])
    region = next((r for r in area.regions if r.type == "WINDOW"), area.regions[0])
    op = bpy.ops.ed.redo if args.get("redo") else bpy.ops.ed.undo
    ok = True
    try:
        with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region):
            ok = "FINISHED" in op()
    except RuntimeError as exc:  # e.g. nothing left to undo -> poll failure
        ok = False
        _log("undo/redo failed:", exc)
    yield float(args.get("settle", 0.06))
    return {"ok": ok}


def cmd_close_extra_windows(args):
    """Close every window except the main one (used by the undo-search labeler)."""
    wm = bpy.context.window_manager
    closed = 0
    for w in list(wm.windows)[1:]:
        with bpy.context.temp_override(window=w):
            bpy.ops.wm.window_close()
        closed += 1
        yield None
    yield 0.05
    return {"closed": closed}


def cmd_exec(args):
    if os.environ.get("LBYC_DEBUG") != "1":
        raise PermissionError("exec disabled (set LBYC_DEBUG=1)")
    ns = {"bpy": bpy, "oracle_state": oracle_state}
    exec(args["code"], ns)  # noqa: S102 - debug-only, local socket, env-gated
    yield None
    return {"result": repr(ns.get("result"))[:4000]}


HANDLERS = {
    "ping": cmd_ping, "load": cmd_load, "oracle": cmd_oracle, "layout": cmd_layout, "project": cmd_project,
    "shot": cmd_shot, "events": cmd_events, "probe": cmd_probe, "pick": cmd_pick, "reports": cmd_reports,
    "undo": cmd_undo, "episode_config": cmd_episode_config,
    "close_extra_windows": cmd_close_extra_windows, "exec": cmd_exec,
}


# --------------------------------------------------------------------------- #
# Socket server driven by a persistent bpy timer                               #
# --------------------------------------------------------------------------- #
def _send(obj):
    conn = _state["conn"]
    if conn is None:
        return
    try:
        conn.sendall((json.dumps(obj, default=str) + "\n").encode("utf-8"))
    except OSError as exc:
        _log("send failed:", exc)
        _state["conn"] = None


def _poll_socket():
    srv = _state["srv"]
    if _state["conn"] is None:
        try:
            conn, _ = srv.accept()
            conn.setblocking(False)
            _state["conn"] = conn
            _state["buf"] = b""
        except BlockingIOError:
            return
    try:
        chunk = _state["conn"].recv(1 << 16)
        if chunk == b"":
            _state["conn"].close()
            _state["conn"] = None
            return
        _state["buf"] += chunk
    except BlockingIOError:
        pass
    except OSError:
        _state["conn"] = None
        return
    while b"\n" in _state["buf"]:
        line, _state["buf"] = _state["buf"].split(b"\n", 1)
        if line.strip():
            _state["queue"].append(json.loads(line.decode("utf-8")))


def _advance_task():
    if _state["task"] is None:
        if not _state["queue"]:
            return TICK_S
        req = _state["queue"].pop(0)
        handler = HANDLERS.get(req.get("cmd"))
        _state["task_id"] = req.get("id")
        if handler is None:
            _send({"id": req.get("id"), "ok": False, "error": f"unknown cmd {req.get('cmd')}"})
            return TICK_S
        _state["task"] = handler(req.get("args", {}))
    try:
        delay = next(_state["task"])
        return TICK_S if delay is None else max(float(delay), TICK_S)
    except StopIteration as stop:
        _send({"id": _state["task_id"], "ok": True, "result": stop.value})
    except Exception as exc:  # noqa: BLE001 - reported to client with traceback
        _send({"id": _state["task_id"], "ok": False, "error": f"{type(exc).__name__}: {exc}",
               "trace": traceback.format_exc()[-1500:]})
    _state["task"] = None
    return TICK_S


def _tick():
    try:
        _poll_socket()
        return _advance_task()
    except Exception:  # noqa: BLE001 - keep the server alive, log loudly
        _log("tick error:\n" + traceback.format_exc())
        return 0.05


def main():
    _install_guards()
    _configure_prefs()
    _register_probe()
    _refresh_keyconfig()
    n_off = _apply_denylist()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(1)
    srv.setblocking(False)
    _state["srv"] = srv
    bpy.app.timers.register(_tick, first_interval=0.2, persistent=True)
    _log(f"listening on 127.0.0.1:{PORT}; sandbox={SANDBOX}; denylisted keymap items={n_off}")


main()
