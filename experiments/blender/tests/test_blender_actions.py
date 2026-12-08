"""Unit tests for the physical action vocabulary and its event translation (no Blender needed)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from blender_actions import (ACTION_DIM, HOT, IMG_H, KEY_TEXT, Action, ActionSpace, SampleContext,
                             popup_anchor, regions_from_layout, to_events)

VIEWPORT = (120.0, 100.0, 2100.0, 1450.0)
# The topbar File / Blender menus sit left of the Edit menu: never a click target.
FORBIDDEN_TOPBAR_X = (0.0, 130.0)


def _ctx(**kw) -> SampleContext:
    base = dict(regions={"VIEW_3D:WINDOW": VIEWPORT}, objects=[("Cube", 900.0, 700.0), ("Sphere", 1300.0, 650.0)])
    base.update(kw)
    return SampleContext(**base)


def _inside(rect, x, y) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


class TestEncoding:
    def test_encode_shape_and_one_hots(self):
        a = Action("transform", 100, 200, 300, 400, key="G", mods=("shift",))
        v = a.encode()
        assert v.shape == (ACTION_DIM,) and v.dtype == np.float32
        assert v[:4].tolist() == pytest.approx([100 / 2560, 200 / 1600, 300 / 2560, 400 / 1600])
        assert v[4:].sum() == pytest.approx(3.0)  # one kind, one key, one modifier

    def test_point_action_end_equals_start(self):
        a = Action("click", 10, 20)
        assert a.end() == (10, 20)
        v = a.encode()
        assert v[0] == v[2] and v[1] == v[3]

    def test_template_and_ctype_are_not_model_inputs(self):
        a = Action("click", 10, 20, template="obj_lock", ctype="properties", opens="unknown", target="x")
        b = Action("click", 10, 20, template="vp_click", ctype="viewport")
        assert np.array_equal(a.encode(), b.encode())

    @pytest.mark.parametrize("a,needle", [
        (Action("click", 1, 2), "left-click"), (Action("rclick", 1, 2), "right-click"),
        (Action("drag", 1, 2, 3, 4, key="B"), "press B"), (Action("orbit", 1, 2, 3, 4), "middle-button"),
        (Action("transform", 1, 2, 3, 4, key="G"), "press G"), (Action("wheel", 1, 2, key="WHEELUPMOUSE"), "up"),
        (Action("key", 1, 2, key="S", mods=("ctrl",)), "CTRL+S"),
    ])
    def test_describe_mentions_gesture(self, a, needle):
        assert needle in a.describe()


class TestEvents:
    def test_click_is_move_press_release_with_flipped_y(self):
        ev = [e for e in to_events(Action("click", 100, 300)) if "type" in e]
        assert [(e["type"], e["value"]) for e in ev] == [("MOUSEMOVE", "NOTHING"), ("LEFTMOUSE", "PRESS"),
                                                          ("LEFTMOUSE", "RELEASE")]
        assert ev[1]["x"] == 100 and ev[1]["y"] == IMG_H - 300

    def test_box_select_presses_b_before_drag(self):
        ev = [e for e in to_events(Action("drag", 100, 300, 400, 500, key="B")) if "type" in e]
        types = [(e["type"], e["value"]) for e in ev]
        assert types[1:3] == [("B", "PRESS"), ("B", "RELEASE")]
        assert types[3] == ("LEFTMOUSE", "PRESS") and types[-1] == ("LEFTMOUSE", "RELEASE")

    def test_text_keys_carry_unicode(self):
        for key, ch in KEY_TEXT.items():
            press = [e for e in to_events(Action("key", 5, 5, key=key)) if e.get("value") == "PRESS"][0]
            assert press["unicode"] == ch

    def test_modifiers_propagate(self):
        press = [e for e in to_events(Action("key", 5, 5, key="S", mods=("ctrl",))) if e.get("value") == "PRESS"][0]
        assert press["ctrl"] is True and "unicode" not in press

    def test_transform_confirms_with_left_click(self):
        ev = [e for e in to_events(Action("transform", 10, 10, 200, 200, key="R")) if "type" in e]
        assert (ev[1]["type"], ev[1]["value"]) == ("R", "PRESS")
        assert [(e["type"], e["value"]) for e in ev[-2:]] == [("LEFTMOUSE", "PRESS"), ("LEFTMOUSE", "RELEASE")]

    def test_coordinates_are_clamped_inside_window(self):
        ev = [e for e in to_events(Action("click", -50, 5000)) if "type" in e]
        assert all(1 <= e["x"] <= 2558 and 1 <= e["y"] <= IMG_H - 1 for e in ev)

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            to_events(Action("teleport", 0, 0))


class TestTemplates:
    def test_object_tab_templates_need_object_tab(self):
        space = ActionSpace()
        assert "obj_lock" not in space.templates(_ctx(props_tab="RENDER"))
        assert "obj_lock" not in space.templates(_ctx(props_tab=None))
        assert {"obj_lock", "obj_field_drag", "obj_field_click"} <= set(space.templates(_ctx(props_tab="OBJECT")))

    def test_edit_mode_adds_extrude_and_select_modes(self):
        t = ActionSpace().templates(_ctx(mode="EDIT_MESH"))
        assert {"vp_E", "key_ONE", "key_TWO", "key_THREE"} <= set(t)
        assert "vp_E" not in ActionSpace().templates(_ctx())

    @pytest.mark.parametrize("kind,expected", [
        ("modal", {"pp_esc", "pp_outside", "pp_confirm", "pp_ret"}),
        ("mode_menu", {"pp_esc", "pp_outside", "pp_mode_item"}),
        ("shading_pie", {"pp_esc", "pp_outside", "pp_pie"}),
        ("add_menu", {"pp_esc", "pp_outside", "pp_box", "pp_ret", "pp_type"}),
    ])
    def test_only_popup_templates_while_surface_open(self, kind, expected):
        assert set(ActionSpace().templates(_ctx(surface=True, popup_kind=kind))) == expected

    def test_every_template_instantiates(self):
        space, rng = ActionSpace(), random.Random(0)
        ctxs = [_ctx(props_tab="OBJECT"), _ctx(mode="EDIT_MESH")]
        ctxs += [_ctx(surface=True, popup_kind=k) for k in ("modal", "mode_menu", "edit_menu", "object_menu",
                                                             "snap_pie", "select_menu", None)]
        for ctx in ctxs:
            for t in space.templates(ctx):
                a = space.make(t, ctx, rng)
                assert a.template == t
                assert a.encode().shape == (ACTION_DIM,)

    def test_unknown_templates_raise(self):
        space, rng, ctx = ActionSpace(), random.Random(0), _ctx()
        for bad in ("vp_nope", "key_nope", "ol_nope", "pr_nope", "pp_nope", "nope"):
            with pytest.raises(KeyError):
                space.make(bad, ctx, rng)


class TestSafetyOfSampledActions:
    def test_viewport_gestures_stay_in_viewport(self):
        space, rng, ctx = ActionSpace(), random.Random(1), _ctx()
        for _ in range(300):
            for t in ("vp_box", "vp_orbit", "vp_G", "vp_click_empty", "vp_wheel"):
                a = space.make(t, ctx, rng)
                assert _inside(VIEWPORT, a.x, a.y) and _inside(VIEWPORT, *a.end())

    def test_box_select_is_anchored_near_objects(self):
        space, rng, ctx = ActionSpace(), random.Random(2), _ctx()
        boxes = [space.make("vp_box", ctx, rng) for _ in range(400)]

        def encloses(a, ox, oy):
            return min(a.x, a.x2) <= ox <= max(a.x, a.x2) and min(a.y, a.y2) <= oy <= max(a.y, a.y2)

        hit = sum(any(encloses(a, ox, oy) for _, ox, oy in ctx.objects) for a in boxes)
        assert hit / len(boxes) > 0.4

    def test_no_sampled_action_clicks_file_menu_or_denylisted_keys(self):
        space, rng = ActionSpace(), random.Random(3)
        ctxs = [_ctx(props_tab="OBJECT")] + [_ctx(surface=True, popup_kind=k)
                                             for k in ("edit_menu", "object_menu", "add_menu", "modal")]
        for ctx in ctxs:
            for t in space.templates(ctx):
                for _ in range(20):
                    a = space.make(t, ctx, rng)
                    in_topbar = a.y < 50
                    assert not (in_topbar and FORBIDDEN_TOPBAR_X[0] <= a.x <= FORBIDDEN_TOPBAR_X[1])
                    assert not (a.key == "Q" and "ctrl" in a.mods)       # quit
                    assert a.key not in ("F12", "F1", "F3")              # render / help / menu search
                    assert not (a.key == "O" and "ctrl" in a.mods)       # open
                    assert not (a.key == "S" and {"shift", "ctrl"} <= set(a.mods))  # save as

    def test_header_menu_popup_anchor_is_below_button(self):
        a = Action("click", *HOT["hdr_add"], template="hdr_add", ctype="menu", opens="add_menu")
        assert popup_anchor(a) == (HOT["hdr_add"][0], HOT["hdr_add"][1] + 40)
        b = Action("rclick", 5, 6, template="vp_rclick")
        assert popup_anchor(b) == (5, 6)


def test_regions_from_layout_flips_y_and_skips_slivers():
    layout = [{"areas": [{"type": "VIEW_3D", "regions": [
        {"type": "WINDOW", "x": 100, "y": 200, "w": 1000, "h": 800},
        {"type": "HEADER", "x": 100, "y": 1000, "w": 1000, "h": 2}]}]}]
    reg = regions_from_layout(layout)
    assert reg == {"VIEW_3D:WINDOW": (100, IMG_H - 1000, 1100, IMG_H - 200)}
    assert regions_from_layout([]) == {}
