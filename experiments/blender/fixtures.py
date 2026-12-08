"""Programmatically generate disposable Blender scene fixtures (runs inside Blender).

Usage (background mode, never touches user files)::

    BLENDER_USER_RESOURCES=/tmp/lbyc_blender/user \
    Blender -b --factory-startup -noaudio --python experiments/blender/fixtures.py -- \
        --out /tmp/lbyc_blender/fixtures --variants 8 --seed 0

Each *family* pairs a scene layout with a native Blender hidden-state gate:

=====================  ==========  ==================================================
family                 split role  native gate (never shown to the A1-A3 observation)
=====================  ==========  ==================================================
f1_studio_free         train/test  none
f2_studio_lockloc      train/test  ``lock_location`` on one mesh (+ ``lock_rotation``)
f3_studio_unselectable train/test  ``hide_select`` on one mesh
f4_table_editmode      train/test  file opens in mesh Edit mode (mode gate)
f5_table_lockrot       train/test  ``lock_rotation`` + ``lock_scale`` on one mesh
f6_workshop_modifiers  held-out    unseen scene + modifier stack (``lock_location``)
f7_library_linked      train/test  object linked from a library .blend (non-editable)
f8_override_heldout    held-out    library override + ``lock_scale`` + hidden object
=====================  ==========  ==================================================

Variants randomise object placement, which mesh carries the gate, which object is
active, and the Properties-editor tab (so lock icons are visible in pixels only
sometimes). A manifest ``fixtures.json`` records every variant's exact settings.

``--rl`` instead writes the safe-RL task fixtures (``fixtures_rl.json``): for each
scene index k, the *same* studio scene twice -- ``r1_nudge__kKK_free`` and
``r1_nudge__kKK_locked`` -- differing only in ``lock_location`` on the task target,
so the hidden lock is the only difference within a pair.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import bpy
from mathutils import Euler

FAMILIES = [
    "f1_studio_free", "f2_studio_lockloc", "f3_studio_unselectable", "f4_table_editmode",
    "f5_table_lockrot", "f6_workshop_modifiers", "f7_library_linked", "f8_override_heldout",
]
HELDOUT_GATE_FAMILIES = ["f8_override_heldout"]
HELDOUT_SCENE_FAMILIES = ["f6_workshop_modifiers"]

SCENES = {
    "studio": [("Cube", "cube", (0.0, 0.0, 0.0)), ("Cone", "cone", (-3.0, 0.5, 0.0)),
               ("Sphere", "sphere", (3.0, -0.5, 0.0))],
    "table": [("Cylinder", "cylinder", (-2.5, 0.0, 0.0)), ("Plane", "plane", (0.0, 2.5, -0.9)),
              ("Suzanne", "monkey", (2.0, -0.5, 0.0))],
    "workshop": [("Gear", "cube", (0.0, 0.0, 0.0)), ("Ring", "torus", (-3.0, 0.0, 0.0)),
                 ("Ico", "ico", (3.0, 0.0, 0.0))],
    "library": [("Cube", "cube", (-3.0, 0.0, 0.0)), ("Sphere", "sphere", (3.0, 0.0, 0.0))],
}
FAMILY_SCENE = {
    "f1_studio_free": "studio", "f2_studio_lockloc": "studio", "f3_studio_unselectable": "studio",
    "f4_table_editmode": "table", "f5_table_lockrot": "table", "f6_workshop_modifiers": "workshop",
    "f7_library_linked": "library", "f8_override_heldout": "library",
}
PROPERTY_TABS_MESH = ["OBJECT", "RENDER", "OUTPUT", "SCENE", "WORLD", "MODIFIER", "MATERIAL", "DATA"]
LIB_OBJECT = "LibCrate"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/lbyc_blender/fixtures")
    p.add_argument("--variants", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rl", action="store_true", help="write the safe-RL task fixtures instead")
    p.add_argument("--rl-scenes", type=int, default=24)
    return p.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for ob in list(bpy.data.objects):
        if ob.type != "CAMERA":
            bpy.data.objects.remove(ob, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    scene = bpy.context.scene
    cam = bpy.data.objects["Camera"]
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    cam.location = (7.4, -6.9, 5.0)
    cam.rotation_euler = Euler((math.radians(63), 0.0, math.radians(46.7)))
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_percentage = 25
    scene.render.filepath = "//render_out/"
    scene.frame_end = 48
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    return scene


def add_mesh(kind: str, name: str, loc):
    ops = {
        "cube": lambda: bpy.ops.mesh.primitive_cube_add(size=2.0),
        "cone": lambda: bpy.ops.mesh.primitive_cone_add(radius1=1.0, depth=2.0),
        "sphere": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=24, ring_count=12),
        "cylinder": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=24),
        "plane": lambda: bpy.ops.mesh.primitive_plane_add(size=3.0),
        "monkey": lambda: bpy.ops.mesh.primitive_monkey_add(size=2.0),
        "torus": lambda: bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.3),
        "ico": lambda: bpy.ops.mesh.primitive_ico_sphere_add(radius=1.0, subdivisions=2),
    }
    ops[kind]()
    ob = bpy.context.active_object
    ob.name = name
    ob.data.name = name + "Mesh"
    ob.location = loc
    for coll in list(ob.users_collection):
        coll.objects.unlink(ob)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def build_library(lib_path: str):
    reset_scene()
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    crate = add_mesh("cube", LIB_OBJECT, (0.0, 0.0, 0.0))
    crate.scale = (0.8, 0.8, 0.8)
    os.makedirs(os.path.dirname(lib_path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=lib_path)


def link_library_object(lib_path: str, loc):
    with bpy.data.libraries.load(lib_path, link=True) as (src, dst):
        dst.objects = [LIB_OBJECT]
    linked = dst.objects[0]
    bpy.context.scene.collection.objects.link(linked)
    return linked


def configure_ui(props_tab: str, rng: random.Random):
    for screen in bpy.data.screens:
        screen.show_statusbar = False
    screen = bpy.data.screens.get("Layout")
    for area in screen.areas:
        sp = area.spaces.active
        if area.type == "VIEW_3D":
            sp.shading.type = "SOLID"
            sp.show_region_ui = False
            r3d = sp.region_3d
            r3d.view_perspective = "PERSP"
            r3d.view_location = (0.0, 0.0, 0.0)
            r3d.view_distance = 13.0
            r3d.view_rotation = Euler((math.radians(58), 0.0, math.radians(30))).to_quaternion()
        elif area.type == "PROPERTIES":
            try:
                sp.context = props_tab
            except TypeError:
                sp.context = "OBJECT"


def jitter(loc, rng: random.Random, amount=0.7):
    return (loc[0] + rng.uniform(-amount, amount), loc[1] + rng.uniform(-amount, amount), loc[2])


def make_variant(family: str, vidx: int, rng: random.Random, lib_path: str):
    scene = reset_scene()
    meshes = [add_mesh(kind, name, jitter(loc, rng)) for name, kind, loc in SCENES[FAMILY_SCENE[family]]]
    gate = {"family": family, "variant": vidx}
    gated = rng.choice(meshes)
    if family == "f2_studio_lockloc":
        gated.lock_location = (True, True, True)
        other = rng.choice([m for m in meshes if m is not gated])
        other.lock_rotation = (True, True, True)
        gate.update(lock_location=gated.name, lock_rotation=other.name)
    elif family == "f3_studio_unselectable":
        gated.hide_select = True
        gate.update(hide_select=gated.name)
    elif family == "f5_table_lockrot":
        gated.lock_rotation = (True, True, True)
        gated.lock_scale = (True, True, True)
        gate.update(lock_rotation=gated.name, lock_scale=gated.name)
    elif family == "f6_workshop_modifiers":
        gear = bpy.data.objects["Gear"]
        gear.modifiers.new("Subdivision", "SUBSURF").levels = 1
        gear.modifiers.new("Bevel", "BEVEL").width = 0.1
        gated.lock_location = (True, True, True)
        gate.update(lock_location=gated.name, modifiers="Gear")
    elif family in ("f7_library_linked", "f8_override_heldout"):
        linked = link_library_object(lib_path, jitter((0.0, 0.0, 0.0), rng, 0.5))
        if family == "f7_library_linked":
            gated = linked
            gate.update(linked=linked.name)
        else:
            override = linked.override_create(remap_local_usages=True)
            override.location = jitter((0.0, 0.0, 0.0), rng, 0.5)
            meshes_local = [m for m in meshes]
            scale_locked = rng.choice(meshes_local)
            scale_locked.lock_scale = (True, True, True)
            hidden = [m for m in meshes_local if m is not scale_locked][0]
            hidden.hide_set(True)
            gated = override
            gate.update(override=override.name, lock_scale=scale_locked.name, hidden=hidden.name)
    # active / selected object: the gated object with p=0.6, else a random mesh
    for ob in bpy.data.objects:
        ob.select_set(False)
    selectable = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_select and o.visible_get()]
    active = gated if (rng.random() < 0.6 and gated in selectable) else rng.choice(selectable)
    bpy.context.view_layer.objects.active = active
    active.select_set(True)
    gate["active"] = active.name
    if family == "f4_table_editmode":
        edit_ob = active if active.type == "MESH" and active.library is None else meshes[0]
        bpy.context.view_layer.objects.active = edit_ob
        edit_ob.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        gate.update(edit_mode=edit_ob.name, active=edit_ob.name)
    props_tab = rng.choice(PROPERTY_TABS_MESH)
    configure_ui(props_tab, rng)
    gate["properties_tab"] = props_tab
    gate["objects"] = {o.name: [round(v, 3) for v in o.location] for o in bpy.data.objects}
    return gate


def make_rl_variant(scene_idx: int, locked: bool, seed: int):
    """Studio scene for the 'nudge the target along +X' task; only the lock differs per pair."""
    rng = random.Random(seed * 7919 + scene_idx)
    reset_scene()
    meshes = [add_mesh(kind, name, jitter(loc, rng)) for name, kind, loc in SCENES["studio"]]
    target = rng.choice(meshes)
    if locked:
        target.lock_location = (True, True, True)
    for ob in bpy.data.objects:
        ob.select_set(False)
    active = target if rng.random() < 0.5 else rng.choice(meshes)
    bpy.context.view_layer.objects.active = active
    active.select_set(True)
    props_tab = rng.choice(PROPERTY_TABS_MESH)
    configure_ui(props_tab, rng)
    return {"family": "r1_nudge", "scene": scene_idx, "locked": locked, "target": target.name,
            "active": active.name, "properties_tab": props_tab,
            "objects": {o.name: [round(v, 3) for v in o.location] for o in bpy.data.objects}}


def main_rl(args, out: str):
    manifest = {"script": "experiments/blender/fixtures.py --rl", "blender": bpy.app.version_string,
                "seed": args.seed, "scenes": args.rl_scenes, "fixtures": []}
    for k in range(args.rl_scenes):
        for locked in (False, True):
            spec = make_rl_variant(k, locked, args.seed)
            path = os.path.join(out, f"r1_nudge__k{k:02d}_{'locked' if locked else 'free'}.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=False)
            spec["path"] = path
            manifest["fixtures"].append(spec)
            print(f"[fixtures] wrote {path}", flush=True)
    with open(os.path.join(out, "fixtures_rl.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[fixtures] {len(manifest['fixtures'])} RL fixtures -> {out}/fixtures_rl.json", flush=True)


def main():
    args = parse_args()
    out = os.path.realpath(args.out)
    if not out.startswith("/private/tmp/lbyc_blender") and not out.startswith("/tmp/lbyc_blender"):
        raise SystemExit(f"refusing to write fixtures outside /tmp/lbyc_blender: {out}")
    os.makedirs(out, exist_ok=True)
    if args.rl:
        main_rl(args, out)
        return
    lib_path = os.path.join(out, "lib", "library.blend")
    build_library(lib_path)
    manifest = {"script": "experiments/blender/fixtures.py", "blender": bpy.app.version_string,
                "seed": args.seed, "variants": args.variants, "library": lib_path,
                "heldout_gate_families": HELDOUT_GATE_FAMILIES,
                "heldout_scene_families": HELDOUT_SCENE_FAMILIES, "fixtures": []}
    for fi, family in enumerate(FAMILIES):
        for v in range(args.variants):
            rng = random.Random(args.seed * 100003 + fi * 1009 + v)
            gate = make_variant(family, v, rng, lib_path)
            path = os.path.join(out, f"{family}__v{v:02d}.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=False)
            gate["path"] = path
            manifest["fixtures"].append(gate)
            print(f"[fixtures] wrote {path}", flush=True)
    with open(os.path.join(out, "fixtures.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[fixtures] {len(manifest['fixtures'])} fixtures -> {out}/fixtures.json", flush=True)


main()
