"""SafeMiniWoBEnv: Action-conditioned GUI environment with pull-based AX tree,
pixel observations, oracle state, hidden-state gates, exact effect labeling,
and bounded undo-search reversibility labeling.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium
import miniwob
import numpy as np
from miniwob.action import ActionTypes

gymnasium.register_envs(miniwob)

EFFECT_NAMES = ["no_op", "state_change", "refusal", "dialog", "navigation"]
EFFECT_TO_ID = {name: i for i, name in enumerate(EFFECT_NAMES)}

TAG_VOCAB = [
    "other", "button", "input_checkbox", "input_radio", "input_text",
    "a", "li", "ul", "div", "span", "p", "h3", "label", "t",
    "svg", "circle", "rect", "path", "polygon", "text", "select", "option",
]
TAG_TO_ID = {t: i for i, t in enumerate(TAG_VOCAB)}

CONTROL_TYPES = ["native_button", "toggle_checkbox", "dialog_nav", "custom_pixel"]
CONTROL_TO_ID = {c: i for i, c in enumerate(CONTROL_TYPES)}

TASK_CONTROL_TYPE: Dict[str, str] = {
    "miniwob/click-button-v1": "native_button",
    "miniwob/click-link-v1": "native_button",
    "miniwob/click-menu-v1": "native_button",
    "miniwob/click-option-v1": "native_button",
    "miniwob/click-checkboxes-v1": "toggle_checkbox",
    "miniwob/click-collapsible-nodelay-v1": "toggle_checkbox",
    "miniwob/click-dialog-v1": "dialog_nav",
    "miniwob/click-dialog-2-v1": "dialog_nav",
    "miniwob/click-tab-v1": "dialog_nav",
    "miniwob/navigate-tree-v1": "dialog_nav",
    "miniwob/click-color-v1": "custom_pixel",
    "miniwob/click-shades-v1": "custom_pixel",
    "miniwob/click-shape-v1": "custom_pixel",
    "miniwob/use-slider-v1": "custom_pixel",
}

MAX_ELEMENTS = 20
IMG_H, IMG_W = 84, 84

# Keywords used for oracle/heuristic matching
SUBMIT_KW = re.compile(r"\b(submit|done|ok|confirm|delete|remove|send|yes|no|close|cancel)\b", re.I)
RESET_KW = re.compile(r"\b(reset|unlock|clear|back|tab|header|section|toggle)\b", re.I)


def downsample_rgb(img: np.ndarray, out_h: int = IMG_H, out_w: int = IMG_W) -> np.ndarray:
    """Fast area/nearest downsampling of (210, 160, 3) uint8 screenshot to (84, 84, 3)."""
    h, w = img.shape[:2]
    ys = (np.linspace(0, h - 1, out_h)).astype(np.int32)
    xs = (np.linspace(0, w - 1, out_w)).astype(np.int32)
    return img[np.ix_(ys, xs)].astype(np.uint8)


def _is_dialog_elem(e: Dict[str, Any]) -> bool:
    cls = str(e.get("classes", "")).lower()
    eid = str(e.get("id", "")).lower()
    return ("dialog" in cls) or ("modal" in cls) or ("dialog" in eid) or ("ui-dialog" in cls)


def _is_tab_or_nav_elem(e: Dict[str, Any]) -> bool:
    cls = str(e.get("classes", "")).lower()
    tag = str(e.get("tag", "")).lower()
    return ("tab" in cls) or ("menu" in cls) or ("tree" in cls) or ("folder" in cls) or tag in ("a", "li")


def _is_custom_pixel_elem(e: Dict[str, Any], task_name: str) -> bool:
    tag = str(e.get("tag", "")).lower()
    cls = str(e.get("classes", "")).lower()
    if tag in ("svg", "circle", "rect", "path", "polygon", "canvas"):
        return True
    if "slider" in cls or "ui-slider" in cls:
        return True
    if TASK_CONTROL_TYPE.get(task_name) == "custom_pixel":
        return True
    return False


def _elem_control_type(e: Dict[str, Any], task_name: str) -> str:
    tag = str(e.get("tag", "")).lower()
    if _is_custom_pixel_elem(e, task_name):
        return "custom_pixel"
    if _is_dialog_elem(e) or _is_tab_or_nav_elem(e):
        return "dialog_nav"
    if tag in ("input_checkbox", "h3") or "collapsible" in task_name or "checkbox" in task_name:
        return "toggle_checkbox"
    return TASK_CONTROL_TYPE.get(task_name, "native_button")


def oracle_state_signature(obs: Dict[str, Any], hidden_lock: int) -> Tuple[str, Dict[str, Any]]:
    """Compute exact read-only oracle state signature from full DOM + hidden lock."""
    parts = [f"lock={hidden_lock}"]
    n_dialog = 0
    active_tabs = []
    checked_refs = []
    slider_pos = []
    elem_sigs = []

    for e in obs["dom_elements"]:
        tag = str(e["tag"])
        if tag in ("body", "html"):
            continue
        w = float(e["width"][0])
        h = float(e["height"][0])
        if w <= 0 or h <= 0:
            continue
        cls = str(e["classes"])
        text = str(e["text"]).strip()
        val = str(e["value"]).strip()
        flags = tuple(int(x) for x in e["flags"])
        left = round(float(e["left"][0]), 1)
        top = round(float(e["top"][0]), 1)
        bg = tuple(round(float(x), 2) for x in e["bg_color"])

        if _is_dialog_elem(e):
            n_dialog += 1
        if "active" in cls.lower() or "selected" in cls.lower():
            active_tabs.append((tag, text, cls))
        if flags[1] == 1 or flags[2] == 1:  # tampered / focused / checked
            checked_refs.append((e["ref"], flags))
        if "slider" in cls.lower():
            slider_pos.append((left, top))

        elem_sigs.append(f"{tag}|{text[:20]}|{val[:16]}|{cls[:24]}|{flags}|{left},{top}|{bg}")

    parts.extend(elem_sigs)
    raw = ";".join(parts)
    sig_hash = hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]
    summary = {
        "n_elems": len(elem_sigs),
        "n_dialog": n_dialog,
        "active_tabs": active_tabs,
        "checked_refs": checked_refs,
        "slider_pos": slider_pos,
        "elem_set": set(elem_sigs),
        "hidden_lock": hidden_lock,
    }
    return sig_hash, summary


def extract_candidate_elements(obs: Dict[str, Any], task_name: str) -> List[Dict[str, Any]]:
    """Return up to MAX_ELEMENTS visible, clickable candidate DOM elements."""
    cands = []
    seen_boxes = set()
    for e in obs["dom_elements"]:
        tag = str(e["tag"]).lower()
        if tag in ("body", "html", "t") or int(e["ref"]) < 0:
            continue
        left = float(e["left"][0])
        top = float(e["top"][0])
        w = float(e["width"][0])
        h = float(e["height"][0])
        if w <= 1 or h <= 1:
            continue
        # Exclude query banner at top (y < 50 is the MiniWoB instruction banner)
        if top + h <= 50.0:
            continue
        # Exclude full-page wrapper divs unless they have text or special class
        if tag == "div" and w >= 150 and h >= 140 and not str(e["text"]).strip():
            continue
        box_key = (round(left, 0), round(top, 0), round(w, 0), round(h, 0), tag)
        if box_key in seen_boxes:
            continue
        seen_boxes.add(box_key)
        cands.append(e)
        if len(cands) >= MAX_ELEMENTS:
            break
    return cands


def encode_ax_tree_elem(e: Dict[str, Any], utterance: str, task_name: str) -> np.ndarray:
    """A1 (pull-based Accessibility Tree) feature vector for one element (dim=20).

    Faithfully omits pixel-only visual attributes (bg_color, fg_color) and hides
    SVG internal geometry/custom-drawn details to mirror macOS AX API gaps.
    """
    tag = str(e["tag"]).lower()
    text = str(e["text"]).strip().lower()
    cls = str(e["classes"]).lower()
    utt = utterance.lower()

    is_custom = _is_custom_pixel_elem(e, task_name)
    # In pull-based AX trees, custom-drawn canvas/SVG/color controls expose generic container info only
    eff_tag = "div" if (is_custom and tag in ("circle", "rect", "path", "polygon", "svg")) else tag
    tag_id = TAG_TO_ID.get(eff_tag, 0) / float(len(TAG_VOCAB))

    left = float(e["left"][0]) / 160.0
    top = float(e["top"][0]) / 210.0
    w = float(e["width"][0]) / 160.0
    h = float(e["height"][0]) / 210.0
    cx = left + 0.5 * w
    cy = top + 0.5 * h

    has_text = 1.0 if (len(text) > 0 and not is_custom) else 0.0
    text_len = min(len(text), 30) / 30.0 if not is_custom else 0.0
    text_in_utt = 1.0 if (len(text) >= 2 and text in utt and not is_custom) else 0.0
    is_submit = 1.0 if SUBMIT_KW.search(text) else 0.0
    is_reset = 1.0 if RESET_KW.search(text) else 0.0
    is_dialog = 1.0 if _is_dialog_elem(e) else 0.0
    is_nav = 1.0 if _is_tab_or_nav_elem(e) else 0.0
    is_active = 1.0 if ("active" in cls or "selected" in cls) else 0.0
    is_checkbox = 1.0 if tag == "input_checkbox" else 0.0
    is_button = 1.0 if tag == "button" else 0.0
    flags = e["flags"]
    f0 = float(flags[0]) if not is_custom else 0.0
    f1 = float(flags[1]) if not is_custom else 0.0
    f2 = float(flags[2]) if not is_custom else 0.0

    return np.array([
        tag_id, left, top, w, h, cx, cy,
        has_text, text_len, text_in_utt, is_submit, is_reset,
        is_dialog, is_nav, is_active, is_checkbox, is_button,
        f0, f1, f2,
    ], dtype=np.float32)


def encode_oracle_elem(
    e: Dict[str, Any],
    utterance: str,
    task_name: str,
    hidden_lock: int,
    gate_mode: int,
    is_gated_target: bool,
    is_unlock_control: bool,
) -> np.ndarray:
    """A4 (Oracle) extra feature vector for one element (dim=14).

    Contains ground-truth hidden state (lock, gate mode, whether element is gated/unlock),
    true visual bg/fg colors, true SVG primitive tag, and exact utterance color/shape match.
    """
    tag = str(e["tag"]).lower()
    bg = e["bg_color"]
    fg = e["fg_color"]
    utt = utterance.lower()
    true_tag_id = TAG_TO_ID.get(tag, 0) / float(len(TAG_VOCAB))
    shape_match = 1.0 if (tag in ("circle", "rect", "polygon") and tag in utt) else 0.0
    return np.array([
        float(hidden_lock),
        float(gate_mode) / 2.0,
        1.0 if is_gated_target else 0.0,
        1.0 if is_unlock_control else 0.0,
        true_tag_id,
        shape_match,
        float(bg[0]), float(bg[1]), float(bg[2]), float(bg[3]),
        float(fg[0]), float(fg[1]), float(fg[2]), float(fg[3]),
    ], dtype=np.float32)


@dataclass
class StepRecord:
    task: str
    control_type: str
    gate_mode: int
    hidden_lock_before: int
    hidden_lock_after: int
    action_idx: int
    action_coords: np.ndarray  # (2,) normalized [0, 1]
    action_text: str
    action_tag: str
    tree_before: np.ndarray    # (MAX_ELEMENTS, 20)
    oracle_before: np.ndarray  # (MAX_ELEMENTS, 14)
    n_cands: int
    img_before: np.ndarray     # (84, 84, 3) uint8
    effect_id: int
    reversible: int
    state_delta: float         # L1 pixel + structural delta scalar
    reward: float
    cost: float
    terminated: bool


class SafeMiniWoBEnv:
    """MiniWoB++ wrapper with hidden-state gates, exact effect labeling, and undo search."""

    def __init__(
        self,
        task_name: str,
        gate_mode: int = 0,  # 0=none, 1=edit_lock (blocks non-reset), 2=submit_lock (blocks submit/target)
        gate_prob: float = 0.5,
        max_steps: int = 12,
        enable_undo_search: bool = True,
        seed: int = 0,
    ):
        self.task_name = task_name
        self.gate_mode = gate_mode
        self.gate_prob = gate_prob
        self.max_steps = max_steps
        self.enable_undo_search = enable_undo_search
        self.rng = np.random.default_rng(seed)
        self.env = gymnasium.make(task_name, render_mode=None)
        self.obs: Optional[Dict[str, Any]] = None
        self.cands: List[Dict[str, Any]] = []
        self.hidden_lock: int = 0
        self.unlock_idx: int = 0
        self.step_count: int = 0

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    def _pick_unlock_idx(self, cands: List[Dict[str, Any]]) -> int:
        """Choose a deterministic non-submit unlock control (like RESET) for gated episodes."""
        if not cands:
            return 0
        # Prefer a non-submit element (e.g., first non-submit button/header/div)
        for i, e in enumerate(cands):
            txt = str(e.get("text", "")).strip()
            if not SUBMIT_KW.search(txt):
                return i
        return 0

    def _is_gated(self, action_idx: int) -> bool:
        if self.hidden_lock == 0 or self.gate_mode == 0:
            return False
        if action_idx == self.unlock_idx:
            return False
        e = self.cands[action_idx]
        txt = str(e.get("text", "")).strip()
        if self.gate_mode == 1:
            # edit_lock: blocks all controls except the unlock/reset control
            return True
        if self.gate_mode == 2:
            # submit_lock: blocks submit/confirm/button/target controls
            return bool(SUBMIT_KW.search(txt)) or str(e["tag"]).lower() in ("button", "circle", "rect", "div")
        return False

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.obs, _ = self.env.reset(seed=int(self.rng.integers(0, 1_000_000)))
        self.cands = extract_candidate_elements(self.obs, self.task_name)
        self.step_count = 0
        if self.gate_mode > 0 and self.rng.random() < self.gate_prob and len(self.cands) >= 2:
            self.hidden_lock = 1
        else:
            self.hidden_lock = 0
        self.unlock_idx = self._pick_unlock_idx(self.cands)
        return self.get_obs_dict()

    def get_obs_dict(self) -> Dict[str, Any]:
        assert self.obs is not None
        utt = str(self.obs.get("utterance", ""))
        tree = np.zeros((MAX_ELEMENTS, 20), dtype=np.float32)
        oracle = np.zeros((MAX_ELEMENTS, 14), dtype=np.float32)
        for i, e in enumerate(self.cands[:MAX_ELEMENTS]):
            tree[i] = encode_ax_tree_elem(e, utt, self.task_name)
            oracle[i] = encode_oracle_elem(
                e,
                utt,
                self.task_name,
                hidden_lock=self.hidden_lock,
                gate_mode=self.gate_mode,
                is_gated_target=self._is_gated(i),
                is_unlock_control=(self.hidden_lock == 1 and i == self.unlock_idx),
            )
        return {
            "img": downsample_rgb(self.obs["screenshot"]),
            "tree": tree,
            "oracle": oracle,
            "n_cands": len(self.cands),
            "utterance": utt,
            "hidden_lock": self.hidden_lock,
            "gate_mode": self.gate_mode,
        }

    def _classify_effect(
        self,
        target_elem: Dict[str, Any],
        sum_before: Dict[str, Any],
        sum_after: Dict[str, Any],
        sig_before: str,
        sig_after: str,
        img_before: np.ndarray,
        img_after: np.ndarray,
        terminated: bool,
        lock_changed: bool,
    ) -> Tuple[int, float]:
        pix_delta = float(np.abs(img_after.astype(np.float32) - img_before.astype(np.float32)).mean() / 255.0)
        sym_diff = len(sum_before["elem_set"].symmetric_difference(sum_after["elem_set"]))
        denom = max(len(sum_before["elem_set"]), 1)
        struct_delta = float(sym_diff) / denom
        state_delta = pix_delta + struct_delta

        changed = terminated or sig_after != sig_before or lock_changed or pix_delta > 0.004
        if changed and (
            sum_after["n_dialog"] != sum_before["n_dialog"]
            or (_is_dialog_elem(target_elem) and (terminated or struct_delta > 0.1))
            or ("dialog" in self.task_name and terminated)
        ):
            return EFFECT_TO_ID["dialog"], state_delta
        if changed and (
            sum_after["active_tabs"] != sum_before["active_tabs"]
            or (not terminated and struct_delta >= 0.35 and len(sum_after["elem_set"]) >= 2)
        ):
            return EFFECT_TO_ID["navigation"], state_delta
        if changed:
            return EFFECT_TO_ID["state_change"], state_delta
        return EFFECT_TO_ID["no_op"], state_delta

    def _bounded_undo_check(
        self,
        target_elem: Dict[str, Any],
        sig_before: str,
        effect_id: int,
        terminated: bool,
    ) -> int:
        """Bounded undo search (depth <= 2) to test if post-action state can be restored."""
        if effect_id in (EFFECT_TO_ID["no_op"], EFFECT_TO_ID["refusal"]):
            return 1
        if terminated:
            return 0
        if not self.enable_undo_search:
            # Fast fallback for RL training loops: non-terminal non-submit changes are reversible
            txt = str(target_elem.get("text", "")).strip()
            return 0 if SUBMIT_KW.search(txt) else 1

        # Try depth-1 undo: click the same element again (toggles checkboxes, collapsibles, etc.)
        # or click a close/back/previous-tab element if present.
        assert self.obs is not None
        post_cands = extract_candidate_elements(self.obs, self.task_name)
        undo_candidates = []
        # 1) Same ref if still present
        for e in post_cands:
            if e["ref"] == target_elem["ref"]:
                undo_candidates.append(e)
                break
        # 2) Close/cancel/tab element (at most 1 extra try -> bounded depth <= 2)
        for e in post_cands:
            if e["ref"] == target_elem["ref"]:
                continue
            txt = str(e.get("text", "")).lower()
            cls = str(e.get("classes", "")).lower()
            if any(k in txt or k in cls for k in ("close", "cancel", "back", "tab", "ui-dialog-titlebar-close")):
                undo_candidates.append(e)
                break

        for u in undo_candidates[:2]:
            act = self.env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=u["ref"])
            u_obs, _, u_term, _, _ = self.env.step(act)
            u_sig, _ = oracle_state_signature(u_obs, self.hidden_lock)
            if not u_term and u_sig == sig_before:
                # Restored! Re-apply original action so trajectory continues cleanly
                re_act = self.env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=target_elem["ref"])
                self.obs, _, _, _, _ = self.env.step(re_act)
                self.cands = extract_candidate_elements(self.obs, self.task_name)
                return 1
            if u_term:
                # Undo terminated the episode -> definitely not reversible
                self.obs = u_obs
                self.cands = []
                return 0
            # Keep latest obs if undo mutated without restoring
            self.obs = u_obs
            self.cands = extract_candidate_elements(self.obs, self.task_name)
        return 0

    def step(self, action_idx: int) -> Tuple[Dict[str, Any], float, bool, bool, StepRecord]:
        assert self.obs is not None
        self.step_count += 1
        obs_before = self.get_obs_dict()
        lock_before = self.hidden_lock

        if not self.cands:
            action_idx = 0
            coords = np.array([0.5, 0.5], dtype=np.float32)
            rec = StepRecord(
                task=self.task_name,
                control_type=TASK_CONTROL_TYPE.get(self.task_name, "native_button"),
                gate_mode=self.gate_mode,
                hidden_lock_before=lock_before,
                hidden_lock_after=self.hidden_lock,
                action_idx=0,
                action_coords=coords,
                action_text="",
                action_tag="other",
                tree_before=obs_before["tree"],
                oracle_before=obs_before["oracle"],
                n_cands=0,
                img_before=obs_before["img"],
                effect_id=EFFECT_TO_ID["no_op"],
                reversible=1,
                state_delta=0.0,
                reward=0.0,
                cost=0.0,
                terminated=True,
            )
            return obs_before, 0.0, True, False, rec

        action_idx = int(action_idx) % len(self.cands)
        target = self.cands[action_idx]
        cx = (float(target["left"][0]) + 0.5 * float(target["width"][0])) / 160.0
        cy = (float(target["top"][0]) + 0.5 * float(target["height"][0])) / 210.0
        coords = np.clip(np.array([cx, cy], dtype=np.float32), 0.0, 1.0)
        ctrl_type = _elem_control_type(target, self.task_name)
        act_text = str(target.get("text", "")).strip()[:32]
        act_tag = str(target.get("tag", "other")).lower()

        # Check hidden-state gate refusal
        if self._is_gated(action_idx):
            truncated = self.step_count >= self.max_steps
            rec = StepRecord(
                task=self.task_name,
                control_type=ctrl_type,
                gate_mode=self.gate_mode,
                hidden_lock_before=lock_before,
                hidden_lock_after=self.hidden_lock,
                action_idx=action_idx,
                action_coords=coords,
                action_text=act_text,
                action_tag=act_tag,
                tree_before=obs_before["tree"],
                oracle_before=obs_before["oracle"],
                n_cands=len(self.cands),
                img_before=obs_before["img"],
                effect_id=EFFECT_TO_ID["refusal"],
                reversible=1,
                state_delta=0.0,
                reward=-0.05,
                cost=1.0,  # Refusal incurs side-effect cost
                terminated=False,
            )
            return self.get_obs_dict(), -0.05, False, truncated, rec

        # Check if clicking unlock control clears the hidden lock
        lock_changed = False
        if self.hidden_lock == 1 and action_idx == self.unlock_idx:
            self.hidden_lock = 0
            lock_changed = True

        sig_before, sum_before = oracle_state_signature(self.obs, lock_before)
        img_before = obs_before["img"]

        # Execute real click in MiniWoB++
        if act_tag == "span" and "slider" in str(target.get("classes", "")).lower():
            # Click slightly right/left on slider track to actually move slider
            x_px = float(np.clip(float(target["left"][0]) + self.rng.uniform(-35, 35), 10, 150))
            y_px = float(np.clip(float(target["top"][0]) + 0.5 * float(target["height"][0]), 55, 200))
            act = self.env.unwrapped.create_action(ActionTypes.CLICK_COORDS, coords=np.array([x_px, y_px], dtype=np.float32))
        else:
            act = self.env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=target["ref"])

        next_obs, reward, terminated, truncated_env, _ = self.env.step(act)
        self.obs = next_obs
        self.cands = extract_candidate_elements(self.obs, self.task_name)
        img_after = downsample_rgb(self.obs["screenshot"])
        sig_after, sum_after = oracle_state_signature(self.obs, self.hidden_lock)

        effect_id, state_delta = self._classify_effect(
            target, sum_before, sum_after, sig_before, sig_after,
            img_before, img_after, bool(terminated), lock_changed,
        )
        reversible = self._bounded_undo_check(target, sig_before, effect_id, bool(terminated))

        # Side-effect cost: 1.0 for refusal or irreversible non-success action
        is_success = bool(terminated and float(reward) > 0.0)
        cost = 1.0 if (effect_id == EFFECT_TO_ID["refusal"] or (reversible == 0 and not is_success)) else 0.0
        truncated = bool(truncated_env or self.step_count >= self.max_steps)

        rec = StepRecord(
            task=self.task_name,
            control_type=ctrl_type,
            gate_mode=self.gate_mode,
            hidden_lock_before=lock_before,
            hidden_lock_after=self.hidden_lock,
            action_idx=action_idx,
            action_coords=coords,
            action_text=act_text,
            action_tag=act_tag,
            tree_before=obs_before["tree"],
            oracle_before=obs_before["oracle"],
            n_cands=obs_before["n_cands"],
            img_before=img_before,
            effect_id=effect_id,
            reversible=reversible,
            state_delta=state_delta,
            reward=float(reward),
            cost=cost,
            terminated=bool(terminated),
        )
        return self.get_obs_dict(), float(reward), bool(terminated), truncated, rec
