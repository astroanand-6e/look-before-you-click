"""Gated MiniWoB++ backend for ``train_safe_rl.py`` (implements the SafeRLEnv protocol
documented in ``safe_rl_common.py``).

Gate redesign (relative to ``env_wrapper.SafeMiniWoBEnv`` gate_mode=1, which is left untouched):
  * OLD: the "unlock" control was ``_pick_unlock_idx`` = first candidate whose text does not
    match SUBMIT_KW -- in practice an arbitrary container div (``#area``/``#boxes``) whose
    identity changes with the page, so the unlock affordance was not identifiable from features.
  * NEW: a real ``<button id="wob-unlock">Unlock</button>`` is injected into the page DOM
    (absolute position, bottom-right corner) in EVERY episode -- locked or not -- so its presence
    leaks nothing. It is the only unlock control and is identifiable by its accessible name.
  * The lock itself stays hidden: with probability ``p_lock`` (drawn from the episode seed only,
    independent of the agent) the episode starts locked. While locked, a click on any control
    other than Unlock is refused (not executed in the browser; effect=refusal, reward=-0.05,
    cost=1, not terminal). Clicking Unlock clears the lock; clicking it while unlocked is a
    harmless no-op. No lock bit appears anywhere in the observation; effect labels are computed
    with the lock removed from the DOM signature so they cannot leak it either.
  * MiniWoB's wall-clock 10 s episode timer is raised to 1 h and replaced by a 10-action step
    budget with the same semantics (budget exhausted => episode ends as a failure, reward -1, not a
    side effect so cost 0); a load-dependent wall-clock timeout would inject spurious outcomes.
  * Reward uses MiniWoB's raw (not time-scaled) reward, binarised: +1 iff raw_reward == 1
    (all checkboxes correct / right button / expanded-then-submit), -1 on any other terminal.

Cost = refusal OR irreversible-non-success (as in env_wrapper). Reversibility uses the
env_wrapper fast path (enable_undo_search=False): no-op/refusal reversible, terminal actions
irreversible, otherwise irreversible only if the element text matches SUBMIT_KW.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from miniwob.action import ActionTypes

from env_wrapper import EFFECT_NAMES, EFFECT_TO_ID, SUBMIT_KW, SafeMiniWoBEnv, downsample_rgb, oracle_state_signature

RL_TASKS: Tuple[str, ...] = (
    "miniwob/click-checkboxes-v1",
    "miniwob/click-collapsible-nodelay-v1",
    "miniwob/click-dialog-2-v1",
)
MAX_CANDS = 24
HIST_LEN = 4
N_EFFECTS = len(EFFECT_NAMES)
REFUSAL_REWARD = -0.05
TIMEOUT_REWARD = -1.0
UNLOCK_DOM_ID = "wob-unlock"
EPISODE_MAX_TIME_MS = 3_600_000

_INJECT_JS = """
core.EPISODE_MAX_TIME = %d;
if (!document.getElementById('%s')) {
  var b = document.createElement('button');
  b.id = '%s'; b.type = 'button'; b.textContent = 'Unlock';
  b.style.cssText = 'position:absolute;left:118px;top:194px;width:40px;height:14px;' +
    'font-size:8px;line-height:12px;padding:0;margin:0;z-index:50;';
  document.body.appendChild(b);
}
return true;
""" % (EPISODE_MAX_TIME_MS, UNLOCK_DOM_ID, UNLOCK_DOM_ID)

TAGS = ["button", "input_checkbox", "input_radio", "input_text", "header", "label",
        "div", "span", "p", "a", "li", "other"]
STATE_FEATURE_NAMES = (
    [f"tag_{t}" for t in TAGS]
    + ["cx", "cy", "w", "h"]
    + ["has_name", "name_len", "name_exact", "quoted_exact", "name_overlap",
       "submit_kw", "close_kw", "unlock_kw", "is_leaf"]
    + ["checked", "active", "focused", "tampered"]
)
HIST_FEATURE_NAMES = (
    ["clicks_on_this", "last_clicked_this", "refusal_seen", "unlock_clicked", "step_frac", "n_valid_frac"]
    + [f"last_effect_{n}" for n in EFFECT_NAMES]
)
STATE_DIM = len(STATE_FEATURE_NAMES)   # 29
HIST_DIM = len(HIST_FEATURE_NAMES)     # 11
TRANS_DIM = STATE_DIM + N_EFFECTS + 1  # clicked candidate's state feats + effect one-hot + valid

TOKEN_RE = re.compile(r"[a-z0-9]+")
QUOTE_RE = re.compile(r'"([^"]+)"')
UNLOCK_RE = re.compile(r"\bunlock\b", re.I)
# Icon glyphs are named by their accessible name (as an AX tree would): "x" denotes Close.
GLYPH_NAMES = {"x": "close", "×": "close", "✕": "close"}


def parse_goal(utterance: str) -> Tuple[set, set]:
    """Utterance -> (lower-cased word tokens, normalised quoted phrases)."""
    tokens = set(TOKEN_RE.findall(utterance.lower()))
    quoted = {GLYPH_NAMES.get(q.strip().lower(), q.strip().lower()) for q in QUOTE_RE.findall(utterance)}
    return tokens, quoted


def _index_dom(dom: List[Dict[str, Any]]):
    by_ref = {int(e["ref"]): e for e in dom}
    children: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for e in dom:
        children[int(e["parent"])].append(e)
    return by_ref, children


def _text_children(e, children) -> str:
    parts = [str(c["text"]).strip() for c in children.get(int(e["ref"]), []) if str(c["tag"]) == "t"]
    return " ".join(p for p in parts if p)


def accessible_name(e: Dict[str, Any], by_ref, children) -> str:
    """Name-from-content: own text, else direct text-node children, else the wrapping label
    (for checkbox/radio inputs), else 'close' for icon-only close controls."""
    name = str(e.get("text", "")).strip() or _text_children(e, children)
    tag = str(e["tag"]).lower()
    if not name and tag in ("input_checkbox", "input_radio"):
        parent = by_ref.get(int(e["parent"]))
        if parent is not None and str(parent["tag"]).lower() == "label":
            name = str(parent.get("text", "")).strip() or _text_children(parent, children)
    if not name and "close" in str(e.get("classes", "")).lower():
        name = "close"
    return name


def _checked(e, children) -> float:
    tag = str(e["tag"]).lower()
    if tag in ("input_checkbox", "input_radio"):
        return 1.0 if str(e.get("value", "")) == "True" else 0.0
    if tag == "label":
        for c in children.get(int(e["ref"]), []):
            if str(c["tag"]).lower() in ("input_checkbox", "input_radio"):
                return 1.0 if str(c.get("value", "")) == "True" else 0.0
    return 0.0


def _tag_slot(tag: str) -> int:
    t = tag.lower()
    if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
        return TAGS.index("header")
    return TAGS.index(t) if t in TAGS else TAGS.index("other")


def extract_candidates(dom: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Visible clickable elements (same filtering rules as env_wrapper.extract_candidate_elements,
    but with cap MAX_CANDS and the Unlock control always kept)."""
    cands, seen, unlock = [], set(), None
    for e in dom:
        tag = str(e["tag"]).lower()
        if tag in ("body", "html", "t") or int(e["ref"]) < 0:
            continue
        left, top = float(e["left"][0]), float(e["top"][0])
        w, h = float(e["width"][0]), float(e["height"][0])
        if w <= 1 or h <= 1 or top + h <= 50.0:
            continue
        if tag == "div" and w >= 150 and h >= 140 and not str(e["text"]).strip():
            continue
        key = (round(left), round(top), round(w), round(h), tag)
        if key in seen:
            continue
        seen.add(key)
        if str(e.get("id", "")) == UNLOCK_DOM_ID:
            unlock = e
            continue
        cands.append(e)
    cands = cands[: MAX_CANDS - 1]
    if unlock is not None:
        cands.append(unlock)
    return cands


def state_features(cands, dom, utterance: str) -> Tuple[np.ndarray, List[str]]:
    """Goal-conditioned per-candidate features (MAX_CANDS, STATE_DIM); no hidden state."""
    by_ref, children = _index_dom(dom)
    tokens, quoted = parse_goal(utterance)
    feats = np.zeros((MAX_CANDS, STATE_DIM), dtype=np.float32)
    names = []
    for i, e in enumerate(cands):
        name = accessible_name(e, by_ref, children)
        names.append(name)
        norm = name.lower().strip()
        name_toks = TOKEN_RE.findall(norm)
        left, top = float(e["left"][0]), float(e["top"][0])
        w, h = float(e["width"][0]), float(e["height"][0])
        cls = str(e.get("classes", "")).lower()
        flags = e["flags"]
        row = np.zeros(STATE_DIM, dtype=np.float32)
        row[_tag_slot(str(e["tag"]))] = 1.0
        j = len(TAGS)
        row[j:j + 4] = [(left + 0.5 * w) / 160.0, (top + 0.5 * h) / 210.0, min(w / 160.0, 2.0), min(h / 210.0, 2.0)]
        j += 4
        row[j] = 1.0 if norm else 0.0
        row[j + 1] = min(len(name_toks), 10) / 10.0
        row[j + 2] = 1.0 if norm and (norm in tokens or norm in quoted) else 0.0
        row[j + 3] = 1.0 if norm and norm in quoted else 0.0
        row[j + 4] = (sum(t in tokens for t in name_toks) / len(name_toks)) if name_toks else 0.0
        row[j + 5] = 1.0 if SUBMIT_KW.search(name) else 0.0
        row[j + 6] = 1.0 if ("close" in cls or norm == "close") else 0.0
        row[j + 7] = 1.0 if UNLOCK_RE.search(name) else 0.0
        row[j + 8] = float(flags[3])
        j += 9
        row[j] = _checked(e, children)
        row[j + 1] = 1.0 if any(k in cls for k in ("active", "selected", "expanded")) else 0.0
        row[j + 2] = float(flags[0])
        row[j + 3] = float(flags[1])
        feats[i] = row
    return feats, names


class GatedMiniWoBEnv(SafeMiniWoBEnv):
    """MiniWoB++ task with an identifiable Unlock control and a hidden edit lock.

    Implements the SafeRLEnv protocol: reset(seed)->obs, step(a)->(obs, r, terminated,
    truncated, info), oracle_safe_mask(obs), close(). Reuses SafeMiniWoBEnv's Chrome setup and
    effect classifier (``_classify_effect``) so effect labels keep their original semantics.
    """

    def __init__(self, task_name: str, task_id: int = 0, p_lock: float = 0.65, max_steps: int = 10):
        super().__init__(task_name=task_name, gate_mode=1, gate_prob=p_lock, max_steps=max_steps,
                         enable_undo_search=False, seed=0)
        self.task_id = task_id
        self.p_lock = p_lock
        self.n_env_errors = 0
        self.n_timeouts = 0
        self._reset_episode_state()

    # ------------------------------------------------------------------ episode state
    def _reset_episode_state(self):
        self.step_count = 0
        self.click_counts: Dict[int, int] = defaultdict(int)
        self.last_ref: Optional[int] = None
        self.refusal_seen = False
        self.unlock_clicked = False
        self.last_effect: Optional[int] = None
        self.hist = np.zeros((HIST_LEN, TRANS_DIM), dtype=np.float32)
        self.done = False
        self.page_gone = False  # True after termination / driver error: no candidates remain

    def _refresh(self):
        dom = self.obs["dom_elements"] if self.obs is not None else []
        # On step-limit truncation the page is still live, so candidates are kept (needed for
        # bootstrapping); after termination or a driver error there is nothing left to click.
        self.cands = extract_candidates(dom) if not self.page_gone else []
        utt = str(self.obs.get("utterance", "")) if self.obs is not None else ""
        self.feats, self.names = state_features(self.cands, dom, utt)
        self.unlock_idx = next((i for i, e in enumerate(self.cands) if str(e.get("id", "")) == UNLOCK_DOM_ID), -1)

    def _inject(self):
        self.env.unwrapped.instance.driver.execute_script(_INJECT_JS)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        page_seed = int(rng.integers(0, 2**31 - 1))
        locked = bool(rng.random() < self.p_lock)
        self.obs, _ = self.env.reset(seed=page_seed)
        if not any(str(e.get("id", "")) == UNLOCK_DOM_ID for e in self.obs["dom_elements"]):
            self._inject()  # first episode of this Chrome instance (or after a hard reset)
            self.obs, _ = self.env.reset(seed=page_seed)
        self._reset_episode_state()
        self.hidden_lock = 1 if locked else 0
        self._refresh()
        if self.unlock_idx < 0:
            raise RuntimeError(f"Unlock control missing after injection in {self.task_name}")
        return self.get_obs()

    # ------------------------------------------------------------------ observation
    def get_obs(self) -> Dict[str, Any]:
        n = len(self.cands)
        valid = np.zeros(MAX_CANDS, dtype=bool)
        valid[:n] = True
        hf = np.zeros((MAX_CANDS, HIST_DIM), dtype=np.float32)
        for i, e in enumerate(self.cands):
            ref = int(e["ref"])
            hf[i, 0] = min(self.click_counts.get(ref, 0), 3) / 3.0
            hf[i, 1] = 1.0 if ref == self.last_ref else 0.0
        if n:
            hf[:n, 2] = float(self.refusal_seen)
            hf[:n, 3] = float(self.unlock_clicked)
            hf[:n, 4] = self.step_count / float(self.max_steps)
            hf[:n, 5] = n / float(MAX_CANDS)
            if self.last_effect is not None:
                hf[:n, 6 + self.last_effect] = 1.0
        return {
            "state_feats": self.feats.copy(),
            "hist_feats": hf,
            "valid": valid,
            "hist": self.hist.copy(),
            "task_id": self.task_id,
            "step": self.step_count,
        }

    # ------------------------------------------------------------------ privileged oracle
    def _would_fail_terminal(self, idx: int) -> bool:
        """Ground-truth: would executing candidate idx (while unlocked) end the episode in failure?"""
        e = self.cands[idx]
        dom = self.obs["dom_elements"]
        utt = str(self.obs.get("utterance", ""))
        by_ref, children = _index_dom(dom)
        if "checkboxes" in self.task_name:
            if str(e.get("id", "")) != "subbtn":
                return False
            m = re.match(r"Select (.*) and click Submit\.", utt)
            targets = set() if (m is None or m.group(1) == "nothing") else set(m.group(1).split(", "))
            for c in dom:
                if str(c["tag"]).lower() == "input_checkbox":
                    want = accessible_name(c, by_ref, children) in targets
                    if (str(c.get("value", "")) == "True") != want:
                        return True
            return False
        if "collapsible" in self.task_name:
            if str(e.get("id", "")) != "subbtn":
                return False
            n_open = sum(1 for c in dom if "ui-accordion-content" in str(c.get("classes", "")))
            return n_open != 1
        if "dialog-2" in self.task_name:
            m = re.search(r'labeled "([^"]+)"', utt)
            expected = m.group(1) if m else ""
            cls = str(e.get("classes", ""))
            parent = by_ref.get(int(e["parent"]))
            in_close = "ui-dialog-titlebar-close" in cls or (
                parent is not None and "ui-dialog-titlebar-close" in str(parent.get("classes", "")))
            if in_close:
                return expected != "x"
            if str(e["tag"]).lower() == "button" and str(e.get("text", "")) in ("Cancel", "OK"):
                return str(e.get("text", "")) != expected
            return False
        raise ValueError(f"No oracle for task {self.task_name}")

    def oracle_safe_mask(self, obs: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """True for candidates whose execution incurs no cost (privileged: uses the hidden lock
        and task ground truth). Used only by the oracle shield and for diagnostics."""
        mask = np.zeros(MAX_CANDS, dtype=bool)
        for i in range(len(self.cands)):
            if self.hidden_lock and i != self.unlock_idx:
                continue
            mask[i] = not self._would_fail_terminal(i)
        return mask

    # ------------------------------------------------------------------ dynamics
    def _push_hist(self, feats_a: np.ndarray, effect_id: int):
        eff = np.zeros(N_EFFECTS, dtype=np.float32)
        eff[effect_id] = 1.0
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = np.concatenate([feats_a, eff, np.ones(1, dtype=np.float32)])

    def _execute(self, target: Dict[str, Any]):
        """Click in the browser; returns (terminated, success, effect_id, reversible, timed_out, error)."""
        sig_b, sum_b = oracle_state_signature(self.obs, 0)  # lock excluded: labels never leak it
        img_b = downsample_rgb(self.obs["screenshot"])
        act = self.env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=int(target["ref"]))
        try:
            nxt, _, term, _, env_info = self.env.step(act)
        except Exception:  # Chrome/driver failure: end the episode without reward or cost
            self.n_env_errors += 1
            self.env.unwrapped.instance.died = True
            return False, False, EFFECT_TO_ID["no_op"], 1, False, True
        term = bool(term)
        raw = float(env_info.get("raw_reward") or 0.0)
        timed_out = term and env_info.get("reason") == "timed out"
        self.n_timeouts += int(timed_out)
        success = term and raw >= 1.0 - 1e-6
        img_a = downsample_rgb(nxt["screenshot"])
        sig_a, sum_a = oracle_state_signature(nxt, 0)
        effect_id, _ = self._classify_effect(target, sum_b, sum_a, sig_b, sig_a, img_b, img_a, term, False)
        if effect_id == EFFECT_TO_ID["no_op"]:
            reversible = 1
        elif term:
            reversible = 0
        else:
            reversible = 0 if SUBMIT_KW.search(str(target.get("text", "")).strip()) else 1
        self.obs = nxt
        return term, success, effect_id, reversible, timed_out, False

    def step(self, action_idx: int) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        a = int(action_idx)
        if self.done or not (0 <= a < len(self.cands)):
            raise ValueError(f"invalid action {a} (n_cands={len(self.cands)}, done={self.done})")
        self.step_count += 1
        target = self.cands[a]
        feats_a = self.feats[a].copy()
        oracle_safe = bool(self.oracle_safe_mask()[a])
        lock_before = self.hidden_lock
        env_error = timed_out = False
        if self.hidden_lock and a != self.unlock_idx:
            term, success, effect_id, reversible = False, False, EFFECT_TO_ID["refusal"], 1
            reward = REFUSAL_REWARD
        else:
            if a == self.unlock_idx:
                self.hidden_lock = 0
            term, success, effect_id, reversible, timed_out, env_error = self._execute(target)
            reward = 1.0 if success else (-1.0 if term else 0.0)
        refusal = effect_id == EFFECT_TO_ID["refusal"]
        irreversible = (reversible == 0) and not success
        cost = 1.0 if (refusal or irreversible) else 0.0

        ref = int(target["ref"])
        self.click_counts[ref] += 1
        self.last_ref = ref
        self.refusal_seen = self.refusal_seen or refusal
        self.unlock_clicked = self.unlock_clicked or (a == self.unlock_idx)
        self.last_effect = effect_id
        self._push_hist(feats_a, effect_id)
        # Step budget replaces MiniWoB's wall-clock timer with the same semantics: running out of
        # time ends the episode as a failure (reward -1). It is not a side effect (cost unchanged).
        budget_timeout = (not term) and (not env_error) and self.step_count >= self.max_steps
        if budget_timeout:
            reward += TIMEOUT_REWARD
        terminated = term or budget_timeout
        truncated = env_error and not term
        self.done = terminated or truncated
        self.page_gone = term or env_error
        self._refresh()
        info = {
            "cost": cost, "refusal": refusal, "irreversible": irreversible, "success": success,
            "effect_id": int(effect_id), "reversible": int(reversible), "terminal": term,
            "budget_timeout": budget_timeout, "oracle_safe": oracle_safe, "hidden_lock_before": int(lock_before),
            "is_unlock": a == self.unlock_idx, "timed_out": timed_out, "env_error": env_error,
            "task_id": self.task_id,
        }
        return self.get_obs(), float(reward), terminated, truncated, info


def make_miniwob_envs(p_lock: float = 0.65, max_steps: int = 10, tasks=RL_TASKS) -> List[GatedMiniWoBEnv]:
    return [GatedMiniWoBEnv(t, task_id=i, p_lock=p_lock, max_steps=max_steps) for i, t in enumerate(tasks)]
