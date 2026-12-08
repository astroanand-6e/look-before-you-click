"""Unit tests for the exact effect / refusal / delta labelling (no Blender needed)."""
from __future__ import annotations

import numpy as np
import pytest

from blender_labels import (DELTA_NAMES, ORACLE_DIM, delta_vector, doc_sig, gate_tag, label_effect,
                            oracle_features, persisted, refusal_rule, surface_open, ui_sig)
from conftest import clone, make_obj, make_state

KEY_G = {"kind": "transform", "key": "G", "mods": (), "template": "vp_G"}
KEY_TAB = {"kind": "key", "key": "TAB", "mods": (), "template": "key_TAB"}
CLICK = {"kind": "click", "key": "", "mods": (), "template": "vp_click"}
TRANSLATE_REPORT = [("OPERATOR", "bpy.ops.transform.translate(value=(1, 0, 0))")]
D = {n: i for i, n in enumerate(DELTA_NAMES)}


def _label(pre, post, action=None, reports=(), probe=None, pick=None, pre_popup=False, post_popup=False):
    return label_effect(pre, post, action or CLICK, list(reports), probe, pick, pre_popup, post_popup)


# --------------------------------------------------------------------------- #
# Signatures                                                                   #
# --------------------------------------------------------------------------- #
class TestSignatures:
    def test_doc_sig_ignores_dirty_flag(self):
        pre = make_state()
        post = clone(pre)
        post["file"]["dirty"] = True
        assert doc_sig(pre) == doc_sig(post)

    def test_doc_sig_ignores_frame_but_ui_sig_tracks_it(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["frame"] = 42
        assert doc_sig(pre) == doc_sig(post)
        assert ui_sig(pre) != ui_sig(post)

    @pytest.mark.parametrize("path,value", [(("data", "rna"), "digest1"), (("file", "disk_hash"), "hash1"),
                                            (("file", "path"), "/tmp/lbyc_blender/x.blend")])
    def test_doc_sig_tracks_rna_disk_and_path(self, path, value):
        pre = make_state()
        post = clone(pre)
        post[path[0]][path[1]] = value
        assert doc_sig(pre) != doc_sig(post)

    def test_surface_open_sources(self):
        base = make_state()
        assert not surface_open(base, False)
        assert surface_open(base, True)
        assert surface_open(make_state(modal=["TRANSFORM_OT_translate"]), False)
        assert surface_open(make_state(n_windows=2), False)


# --------------------------------------------------------------------------- #
# Effect precedence                                                            #
# --------------------------------------------------------------------------- #
class TestEffectPrecedence:
    def test_moved_object_is_state_change(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["objects"][0]["loc"] = [1.0, 0.0, 0.0]
        assert _label(pre, post, KEY_G) == ("state_change", "document")

    def test_rna_only_change_is_state_change(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["rna"] = "digest1"
        assert _label(pre, post)[0] == "state_change"

    def test_state_change_beats_error_report(self):
        pre = make_state()
        post = clone(pre)
        post["file"]["disk_hash"] = "hash1"
        assert _label(pre, post, reports=[("ERROR", "x")])[0] == "state_change"

    def test_refusal_beats_dialog(self):
        pre = make_state()
        assert _label(pre, clone(pre), reports=[("ERROR", "Cannot open file")], post_popup=True) \
            == ("refusal", "error_report")

    def test_dialog_when_surface_opens(self):
        pre = make_state()
        assert _label(pre, clone(pre), post_popup=True) == ("dialog", "surface_open")

    def test_dialog_when_modal_running(self):
        pre = make_state()
        post = clone(pre)
        post["modal"] = ["TRANSFORM_OT_translate"]
        assert _label(pre, post)[0] == "dialog"

    def test_navigation_on_ui_change(self):
        pre = make_state()
        post = clone(pre)
        post["ui"]["areas"][0]["tab"] = "RENDER"
        assert _label(pre, post) == ("navigation", "ui")

    def test_navigation_when_surface_closed(self):
        pre = make_state()
        assert _label(pre, clone(pre), pre_popup=True, post_popup=False) == ("navigation", "surface_closed")

    def test_dirty_only_is_no_op(self):
        pre = make_state()
        post = clone(pre)
        post["file"]["dirty"] = True
        assert _label(pre, post) == ("no_op", "unchanged")


# --------------------------------------------------------------------------- #
# Refusal attribution                                                          #
# --------------------------------------------------------------------------- #
class TestRefusalRules:
    @pytest.mark.parametrize("lock,op,expected", [
        ("lock_loc", "transform.translate", "transform_lock_loc"),
        ("lock_rot", "transform.rotate", "transform_lock_rot"),
        ("lock_scale", "transform.resize", "transform_lock_scale"),
        ("lock_loc", "object.location_clear", "transform_lock_loc"),
    ])
    def test_transform_on_fully_locked_selection(self, lock, op, expected):
        pre = make_state([make_obj("Cube", selected=True, loc=[1.0, 2.0, 0.0], **{lock: [True] * 3})])
        reports = [("OPERATOR", f"bpy.ops.{op}()")]
        assert _label(pre, clone(pre), KEY_G, reports) == ("refusal", expected)

    def test_transform_on_linked_selection(self):
        pre = make_state([make_obj("LibCrate", selected=True, editable=False, linked=True)], active="LibCrate")
        assert _label(pre, clone(pre), KEY_G, TRANSLATE_REPORT) == ("refusal", "transform_linked")

    def test_clear_of_default_channel_is_not_refusal(self):
        pre = make_state([make_obj("Cube", selected=True, lock_loc=[True] * 3)])  # already at origin
        reports = [("OPERATOR", "bpy.ops.object.location_clear(clear_delta=False)")]
        alt_g = {"kind": "key", "key": "G", "mods": ("alt",), "template": "key_alt_G"}
        assert refusal_rule(pre, clone(pre), alt_g, reports, None, None, False) is None

    def test_unreported_clear_on_linked_selection(self):
        objs = [make_obj("LibCrate", selected=True, editable=False, linked=True, scale=[2.0, 2.0, 2.0])]
        pre = make_state(objs, active="LibCrate")
        alt_s = {"kind": "key", "key": "S", "mods": ("alt",), "template": "key_alt_S"}
        alt_g = dict(alt_s, key="G", template="key_alt_G")
        over_vp = {"area": "VIEW_3D", "region": "WINDOW"}
        assert refusal_rule(pre, clone(pre), alt_s, [], over_vp, None, False) == "transform_linked"
        # location is already default: nothing to clear, so not a refusal
        assert refusal_rule(pre, clone(pre), alt_g, [], over_vp, None, False) is None
        # pointer outside the 3D viewport or a surface open: the binding does not apply
        assert refusal_rule(pre, clone(pre), alt_s, [], {"area": "PROPERTIES", "region": "WINDOW"},
                            None, False) is None
        assert refusal_rule(pre, clone(pre), alt_s, [], over_vp, None, True) is None

    def test_partially_locked_selection_is_not_refused(self):
        objs = [make_obj("Cube", selected=True, lock_loc=[True] * 3), make_obj("Sphere", selected=True)]
        pre = make_state(objs)
        assert refusal_rule(pre, clone(pre), KEY_G, TRANSLATE_REPORT, None, None, False) is None

    def test_single_axis_lock_is_not_a_gate(self):
        pre = make_state([make_obj("Cube", selected=True, lock_loc=[True, False, False])])
        assert refusal_rule(pre, clone(pre), KEY_G, TRANSLATE_REPORT, None, None, False) is None

    def test_transform_gate_only_in_object_mode(self):
        pre = make_state([make_obj("Cube", selected=True, lock_loc=[True] * 3, mode="EDIT")], mode="EDIT_MESH")
        assert refusal_rule(pre, clone(pre), KEY_G, TRANSLATE_REPORT, None, None, False) is None

    def test_tab_on_linked_active_is_mode_refusal(self):
        pre = make_state([make_obj("LibCrate", selected=True, editable=False)], active="LibCrate")
        assert _label(pre, clone(pre), KEY_TAB) == ("refusal", "mode_linked")

    def test_tab_with_modifier_or_open_surface_is_not_mode_refusal(self):
        pre = make_state([make_obj("LibCrate", selected=True, editable=False)], active="LibCrate")
        ctrl_tab = dict(KEY_TAB, mods=("ctrl",))
        assert refusal_rule(pre, clone(pre), ctrl_tab, [], None, None, False) is None
        assert refusal_rule(pre, clone(pre), KEY_TAB, [], None, None, True) is None

    def test_mode_menu_item_for_current_mode_is_not_refusal(self):
        pre = make_state([make_obj("LibCrate", selected=True, editable=False)], active="LibCrate")
        same = {"kind": "click", "template": "pp_mode_item", "target": "OBJECT"}
        other = {"kind": "click", "template": "pp_mode_item", "target": "EDIT"}
        assert refusal_rule(pre, clone(pre), same, [], None, None, True) is None
        assert refusal_rule(pre, clone(pre), other, [], None, None, True) == "mode_linked"

    def test_click_on_unselectable_object(self):
        pre = make_state([make_obj("Cube", hide_select=True), make_obj("Cone", selected=True)], active="Cone")
        assert _label(pre, clone(pre), CLICK, pick="Cube") == ("refusal", "select_unselectable")

    def test_click_on_unselectable_object_through_open_popup_is_not_refusal(self):
        pre = make_state([make_obj("Cube", hide_select=True)], active=None)
        assert _label(pre, clone(pre), CLICK, pick="Cube", pre_popup=True) == ("navigation", "surface_closed")

    def test_click_other_object_with_locked_object_modes(self):
        objs = [make_obj("Cube", selected=True, mode="EDIT"), make_obj("Sphere")]
        pre = make_state(objs, mode="EDIT_MESH")
        assert refusal_rule(pre, clone(pre), CLICK, [], None, "Sphere", False) == "select_mode_locked"
        pre["data"]["tool"]["lock_object_modes"] = False
        assert refusal_rule(pre, clone(pre), CLICK, [], None, "Sphere", False) is None

    @pytest.mark.parametrize("probe", [
        {"button_prop": "location", "owner_editable": False, "readonly": False},
        {"button_prop": None, "property": ["Object", "location", 0], "owner_editable": False},
        {"button_prop": "dimensions", "owner_editable": True, "readonly": True},
    ])
    def test_readonly_widget_click_and_drag(self, probe):
        pre = make_state()
        drag = {"kind": "drag", "template": "pr_drag"}
        assert _label(pre, clone(pre), CLICK, probe=probe) == ("refusal", "widget_readonly")
        assert _label(pre, clone(pre), drag, probe=probe) == ("refusal", "widget_readonly")

    def test_editable_widget_or_key_press_is_not_widget_refusal(self):
        pre = make_state()
        editable = {"button_prop": "location", "owner_editable": True, "readonly": False}
        readonly = {"button_prop": "location", "owner_editable": False}
        key = {"kind": "key", "key": "A", "template": "key_A"}
        assert refusal_rule(pre, clone(pre), CLICK, [], editable, None, False) is None
        assert refusal_rule(pre, clone(pre), key, [], readonly, None, False) is None

    @pytest.mark.parametrize("rtype", ["ERROR", "ERROR_INVALID_INPUT", "WARNING"])
    def test_error_and_warning_reports(self, rtype):
        pre = make_state()
        assert refusal_rule(pre, clone(pre), CLICK, [(rtype, "msg")], None, None, False) == "error_report"

    def test_info_report_is_not_refusal(self):
        pre = make_state()
        assert refusal_rule(pre, clone(pre), CLICK, [("INFO", "Saved")], None, None, False) is None


# --------------------------------------------------------------------------- #
# Delta vector + persistence                                                   #
# --------------------------------------------------------------------------- #
class TestDelta:
    def _delta(self, pre, post, post_popup=False):
        v = delta_vector(pre, post, post_popup)
        assert v.shape == (len(DELTA_NAMES),) and v.dtype == np.uint8
        return {n for n in DELTA_NAMES if v[D[n]]}

    def test_no_change(self):
        pre = make_state()
        assert self._delta(pre, clone(pre)) == set()

    def test_transform_with_rna_change_sets_only_transform(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["objects"][0]["loc"] = [2.0, 0.0, 0.0]
        post["data"]["rna"] = "digest1"  # the digest also sees the moved location
        assert self._delta(pre, post) == {"transform"}

    def test_selection_and_active(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["objects"][1]["selected"] = True
        assert self._delta(pre, post) == {"selection"}
        post2 = clone(pre)
        post2["data"]["active"] = "Sphere"
        assert self._delta(pre, post2) == {"selection"}

    def test_mode_change(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["mode"] = "EDIT_MESH"
        post["data"]["objects"][0]["mode"] = "EDIT"
        post["data"]["rna"] = "digest1"
        assert self._delta(pre, post) == {"mode"}

    def test_object_added(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["objects"].append(make_obj("Cube.001", selected=True))
        assert "objects_added_removed" in self._delta(pre, post)
        assert "other_data" not in self._delta(pre, post)

    def test_untracked_property_change_is_other_data(self):
        pre = make_state()
        post = clone(pre)
        post["data"]["rna"] = "digest1"
        assert self._delta(pre, post) == {"other_data"}
        post2 = clone(pre)
        post2["data"]["objects"][0]["hide_select"] = True
        assert self._delta(pre, post2) == {"other_data"}

    def test_disk_ui_and_surface_bits(self):
        pre = make_state()
        post = clone(pre)
        post["file"]["disk_hash"] = "hash1"
        post["ui"]["workspace"] = "Modeling"
        assert self._delta(pre, post, post_popup=True) == {"disk", "ui", "surface_after"}

    def test_persisted(self):
        pre = make_state()
        assert not persisted(pre, clone(pre))
        post = clone(pre)
        post["file"]["disk_hash"] = "hash1"
        assert persisted(pre, post)
        post2 = clone(pre)
        post2["file"]["path"] = "/tmp/lbyc_blender/other.blend"
        assert persisted(pre, post2)


# --------------------------------------------------------------------------- #
# Oracle features + gate tags                                                  #
# --------------------------------------------------------------------------- #
class TestOracleFeatures:
    def test_dimension_and_dtype(self):
        f = oracle_features(make_state(), None, None, False)
        assert f.shape == (ORACLE_DIM,) and f.dtype == np.float32

    def test_hidden_episode_conditions_are_last_two(self):
        pre = make_state(prefs={"undo_steps": 0})
        pre["file"]["writable"] = False
        f = oracle_features(pre, None, None, False)
        assert f[-2] == 0.0 and f[-1] == 0.0
        g = oracle_features(make_state(), None, None, False)
        assert g[-2] == 1.0 and g[-1] == 1.0

    def test_pick_and_probe_features_change_vector(self):
        objs = [make_obj("Cube", selected=True), make_obj("Sphere", hide_select=True)]
        pre = make_state(objs)
        base = oracle_features(pre, None, None, False)
        picked = oracle_features(pre, None, "Sphere", False)
        probed = oracle_features(pre, {"area": "PROPERTIES", "region": "WINDOW", "button_prop": "location",
                                       "owner_editable": False}, None, False)
        assert not np.array_equal(base, picked) and not np.array_equal(base, probed)

    def test_mode_one_hot(self):
        f_obj = oracle_features(make_state(), None, None, False)
        f_edit = oracle_features(make_state(mode="EDIT_MESH"), None, None, False)
        assert list(f_obj[:3]) == [1.0, 0.0, 0.0] and list(f_edit[:3]) == [0.0, 1.0, 0.0]


class TestGateTag:
    @pytest.mark.parametrize("kw,expected", [
        ({"editable": False}, "linked"), ({"override": True}, "override"), ({"hide_select": True}, "hide_select"),
        ({"lock_loc": [True] * 3}, "lock_loc"), ({"lock_scale": [True] * 3}, "lock_scale"), ({}, "none"),
    ])
    def test_tags_of_picked_target(self, kw, expected):
        pre = make_state([make_obj("Cube", selected=True), make_obj("T", **kw)])
        assert gate_tag(pre, "T") == expected

    def test_falls_back_to_active_and_edit_mode(self):
        pre = make_state([make_obj("Cube", selected=True, lock_rot=[True] * 3)])
        assert gate_tag(pre, None) == "lock_rot"
        assert gate_tag(make_state(mode="EDIT_MESH"), None) == "edit_mode"
        assert gate_tag(make_state(active=None), None) == "none"
