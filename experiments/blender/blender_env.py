"""Real Blender 5.2 GUI environment: observations, physical actions, exact labels.

One :class:`BlenderEnv` drives one disposable GUI Blender session through the
in-process bridge (``blender_bridge.py``, line-delimited JSON over 127.0.0.1).

Per step it records
  * observations: 128x128 window screenshot, 32x32 patch around the pointer,
    derived macOS AX features (A1), exact oracle features incl. hidden gates (A4);
  * the physical action (coordinates / key / modifiers);
  * exact labels: 5-class effect with gate-attributed refusals, an 8-way exact
    Delta-s vector, and document-level reversibility from a *live* bounded search
    (depth <= 2 over ESC / ``bpy.ops.ed.undo`` / ``ed.redo`` / re-apply), after
    which the post-action document is restored (``restored`` flag).

Safety: every episode opens a fresh copy of a fixture inside
``/tmp/lbyc_blender/work/w<k>/``; Blender runs with factory settings, an isolated
user-resource dir and TMPDIR inside the sandbox; the bridge kills the session on
any save/load/render path outside the sandbox and disables denylisted keymap
items; extra OS windows (file browsers, preferences) are closed before the next
action.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from blender_actions import (IMG_H, IMG_W, Action, ActionSpace, SampleContext, VIEWPORT_HOTKEY, popup_anchor,
                             regions_from_layout, to_events)
from blender_ax import AXReader
from blender_labels import (EFFECT_ID, delta_vector, doc_sig, gate_tag, label_effect, oracle_features, persisted,
                            surface_open)

BLENDER_BIN = os.environ.get("LBYC_BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
SANDBOX = os.path.realpath("/tmp/lbyc_blender")
BRIDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_bridge.py")
OBS_SIZE, PATCH_SIZE, PATCH_SRC = 128, 32, 128
RPC_TIMEOUT_S = 40.0
ACTION_SETTLE_S = 0.15
TOGGLE_CTYPES = ("properties", "outliner", "menu")


class BridgeError(RuntimeError):
    """The Blender session failed, timed out or refused a command."""


class SandboxViolation(RuntimeError):
    """The document left the sandbox (should be impossible: bridge kill switch)."""


class RPCClient:
    def __init__(self, port: int, timeout: float = RPC_TIMEOUT_S, connect_timeout: float = 90.0):
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
                break
            except OSError as exc:
                if time.time() - t0 > connect_timeout:
                    raise BridgeError(f"cannot connect to bridge on port {port}: {exc}") from exc
                time.sleep(0.3)
        self.fh = self.sock.makefile("rb")
        self.i = 0

    def __call__(self, cmd: str, **args: Any) -> Any:
        self.i += 1
        try:
            self.sock.sendall((json.dumps({"id": self.i, "cmd": cmd, "args": args}) + "\n").encode())
            line = self.fh.readline()
        except (OSError, socket.timeout) as exc:
            raise BridgeError(f"{cmd}: transport failure: {exc}") from exc
        if not line:
            raise BridgeError(f"{cmd}: bridge closed the connection (Blender exited?)")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise BridgeError(f"{cmd}: {resp.get('error')}\n{resp.get('trace', '')}")
        return resp["result"]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class BlenderInstance:
    """One disposable GUI Blender session (factory settings, isolated config, sandboxed files)."""

    def __init__(self, worker: int, port: int):
        self.worker, self.port = worker, port
        self.workdir = os.path.join(SANDBOX, "work", f"w{worker}")
        self.tmpdir = os.path.join(SANDBOX, "tmp", f"w{worker}")
        self.proc: Optional[subprocess.Popen] = None
        self.rpc: Optional[RPCClient] = None
        self.pid: Optional[int] = None
        self.log_path = os.path.join(SANDBOX, "logs", f"blender_w{worker}.log")

    def episode_path(self) -> str:
        # The document lives in its own folder so a read-only folder can block saving
        # (an episode-level hidden condition) without blocking screenshots.
        return os.path.join(self.workdir, "doc", "ep.blend")

    def start(self, first_fixture: str) -> None:
        for d in (self.workdir, os.path.dirname(self.episode_path()), self.tmpdir,
                  os.path.dirname(self.log_path), os.path.join(SANDBOX, "user")):
            os.makedirs(d, exist_ok=True)
        os.chmod(os.path.dirname(self.episode_path()), 0o755)
        shutil.copyfile(first_fixture, self.episode_path())
        env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(SANDBOX, "user"), LBYC_PORT=str(self.port),
                   LBYC_SANDBOX=SANDBOX, TMPDIR=self.tmpdir + os.sep)
        env.pop("LBYC_DEBUG", None)  # never expose the debug exec command during data collection
        cmd = [BLENDER_BIN, "--factory-startup", "-noaudio", "--no-window-focus", "--enable-event-simulate",
               "-p", "0", "0", "1280", "800", self.episode_path(), "--python", BRIDGE]
        log = open(self.log_path, "a")  # noqa: SIM115 - owned by the child process lifetime
        self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.rpc = RPCClient(self.port)
        self.pid = int(self.rpc("ping")["pid"])

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        folder = os.path.dirname(self.episode_path())
        if os.path.isdir(folder):
            os.chmod(folder, 0o755)  # leave the sandbox deletable
        if self.rpc is not None:
            self.rpc.close()
            self.rpc = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


@dataclass
class Obs:
    full: Optional[np.ndarray]  # (1600, 2560, 3) uint8 window screenshot (None when pixels=False)
    small: Optional[np.ndarray]  # (400, 640, 3) uint8 (VLM input)
    img: Optional[np.ndarray]   # (3, 128, 128) uint8
    oracle: Dict[str, Any]
    popup: bool                 # probe swallowed -> popup / text edit open
    ax: Optional[np.ndarray]    # derived AX features
    proj: List[Tuple[str, float, float]]


class BlenderEnv:
    """``pixels=False`` skips the screenshot and the AX read (consumers that only need the
    oracle, e.g. safe-RL runs without a world-model shield); labels are unaffected."""

    def __init__(self, worker: Any = 0, port: int = 47101, seed: int = 0, pixels: bool = True):
        self.inst = BlenderInstance(worker, port)
        self.space = ActionSpace()
        self.rng = random.Random(seed)
        self.pixels = pixels
        self.ax: Optional[AXReader] = None
        self.regions: Dict[str, Tuple[float, float, float, float]] = {}
        self.cur: Optional[Obs] = None
        self.popup_kind: Optional[str] = None
        self.anchor: Tuple[float, float] = VIEWPORT_HOTKEY
        self.t = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self, fixture_path: str) -> None:
        self.inst.start(fixture_path)
        self.ax = AXReader(self.inst.pid) if self.pixels else None

    def close(self) -> None:
        self.inst.stop()

    def call(self, cmd: str, **args: Any) -> Any:
        if self.inst.rpc is None or not self.inst.alive():
            raise BridgeError("Blender session is not running")
        return self.inst.rpc(cmd, **args)

    def reset(self, fixture_path: str, undo_steps: int = 64, readonly: bool = False) -> Obs:
        """Open a fresh disposable copy of ``fixture_path`` (never the fixture itself).

        Hidden episode-level conditions (invisible in the main window):
        ``undo_steps`` -- Blender's *Undo Steps* preference (0 disables undo);
        ``readonly``   -- the document folder is read-only, so saving fails.
        """
        ep = self.inst.episode_path()
        folder = os.path.dirname(ep)
        os.chmod(folder, 0o755)
        for name in os.listdir(folder):
            os.remove(os.path.join(folder, name))
        shutil.copyfile(fixture_path, ep)
        if readonly:
            os.chmod(folder, 0o555)
        self.call("load", path=ep, settle=0.3)
        self.call("episode_config", undo_steps=int(undo_steps))
        self.call("close_extra_windows")
        self.regions = regions_from_layout(self.call("layout"))
        self.popup_kind, self.anchor, self.t = None, VIEWPORT_HOTKEY, 0
        self.cur = self._observe()
        if surface_open(self.cur.oracle, self.cur.popup):  # e.g. stale popup from the previous episode
            self.call("events", events=to_events(Action("key", *VIEWPORT_HOTKEY, key="ESC")), settle=0.1)
            self.cur = self._observe()
        return self.cur

    # ------------------------------------------------------------------ observation
    def _observe(self) -> Obs:
        if not self.pixels:
            oracle = self.call("oracle")
            popup = self.call("probe", here=True)["hit"] is None
            proj = [(p["name"], float(p["x"]), IMG_H - float(p["y"])) for p in self.call("project")]
            return Obs(None, None, None, oracle, popup, None, proj)
        shot = os.path.join(self.inst.workdir, "shot.png")
        self.call("shot", path=shot)
        im = Image.open(shot).convert("RGB")
        if im.size != (IMG_W, IMG_H):
            raise BridgeError(f"unexpected screenshot size {im.size}; expected {(IMG_W, IMG_H)}")
        full = np.asarray(im)
        small_im = im.reduce(4)
        img = np.asarray(small_im.resize((OBS_SIZE, OBS_SIZE), Image.BOX)).transpose(2, 0, 1).copy()
        oracle = self.call("oracle")
        popup = self.call("probe", here=True)["hit"] is None
        ax = self.ax.features() if self.ax is not None else np.zeros(12, np.float32)
        proj = [(p["name"], float(p["x"]), IMG_H - float(p["y"])) for p in self.call("project")]
        return Obs(full, np.asarray(small_im), img, oracle, popup, ax, proj)

    def context(self) -> SampleContext:
        o = self.cur.oracle
        top_level = [d for d in o["data"]["objects"] if d.get("parent") is None]
        tabs = [a.get("tab") for a in o["ui"]["areas"] if a["type"] == "PROPERTIES"]
        return SampleContext(regions=self.regions, objects=self.cur.proj, n_outliner_rows=1 + len(top_level),
                             surface=surface_open(o, self.cur.popup), popup_kind=self._popup_kind_now(),
                             anchor=self.anchor, mode=o["data"]["mode"], workspace=o["ui"]["workspace"],
                             props_tab=tabs[0] if tabs else None)

    def _popup_kind_now(self) -> Optional[str]:
        o = self.cur.oracle
        if o.get("modal"):
            return "modal"
        if self.cur.popup:
            return self.popup_kind or "unknown"
        if o.get("n_windows", 1) > 1:
            return "window"
        return None

    @staticmethod
    def _patch(full: np.ndarray, a: Action) -> np.ndarray:
        h = PATCH_SRC // 2
        x0 = int(min(max(round(a.x) - h, 0), IMG_W - PATCH_SRC))
        y0 = int(min(max(round(a.y) - h, 0), IMG_H - PATCH_SRC))
        crop = Image.fromarray(full[y0:y0 + PATCH_SRC, x0:x0 + PATCH_SRC])
        return np.asarray(crop.resize((PATCH_SIZE, PATCH_SIZE), Image.BOX)).transpose(2, 0, 1).copy()

    # ------------------------------------------------------------------ step
    def _execute(self, a: Action) -> List[List[str]]:
        return self.call("events", events=to_events(a), settle=ACTION_SETTLE_S)["reports"]

    def step(self, a: Action, keep_vlm: bool = False) -> Dict[str, Any]:
        pre = self.cur
        pre_surface = surface_open(pre.oracle, pre.popup)
        popup_kind_before = self._popup_kind_now()
        t0 = time.time()
        probe, pick = None, None
        if not pre_surface:
            # Hovering the target first is what a user does; it cannot close anything
            # because no transient surface is open.
            probe = self.call("probe", x=a.x, y=IMG_H - a.y)["hit"]
            if a.kind in ("click", "rclick", "drag", "transform"):
                pick = self.call("pick", x=a.x, y=IMG_H - a.y)["object"]
        patch = self._patch(pre.full, a) if pre.full is not None else None
        t1 = time.time()
        reports = self._execute(a)
        t2 = time.time()
        post_o = self.call("oracle")
        post_popup = self.call("probe", here=True)["hit"] is None
        adict = {"kind": a.kind, "key": a.key, "mods": a.mods, "template": a.template, "target": a.target}
        effect, reason = label_effect(pre.oracle, post_o, adict, reports, probe, pick, pre.popup, post_popup)
        delta = delta_vector(pre.oracle, post_o, post_popup)
        rev, depth, restored = self._reversibility(a, pre.oracle, post_o, post_popup)
        t3 = time.time()
        terminal = post_o["file"]["path"] != pre.oracle["file"]["path"]
        self._update_popup_kind(a, pre_surface, post_o, post_popup)
        self.cur, guard_closed = self._observe_guarded()
        self.t += 1
        rec = {
            "img": pre.img, "patch": patch, "ax": pre.ax,
            "orc": oracle_features(pre.oracle, probe, pick, pre.popup), "act": a.encode(),
            "template": a.template, "ctype": a.ctype, "kind": a.kind, "key": a.key, "mods": "+".join(a.mods),
            "xy": np.array([a.x, a.y, *a.end()], np.float32), "target": a.target,
            "effect": EFFECT_ID[effect], "effect_name": effect, "reason": reason, "rev": int(rev),
            "undo_depth": int(depth), "restored": bool(restored), "delta": delta,
            "gate": gate_tag(pre.oracle, pick), "pick": pick or "", "probe_area": (probe or {}).get("area") or "",
            "pre_surface": bool(pre_surface), "popup_kind": popup_kind_before or "",
            "post_surface": bool(surface_open(post_o, post_popup)), "terminal": bool(terminal),
            "guard_closed": bool(guard_closed), "dirty_before": bool(pre.oracle["file"]["dirty"]),
            "reports": [f"{t}:{m[:160]}" for t, m in reports][:8], "step": self.t - 1,
            "ms_probe": round((t1 - t0) * 1e3, 1), "ms_action": round((t2 - t1) * 1e3, 1),
            "ms_label": round((t3 - t2) * 1e3, 1),
        }
        if keep_vlm:
            rec["vlm"] = pre.small
        return rec

    def _update_popup_kind(self, a: Action, pre_surface: bool, post_o: Dict[str, Any], post_popup: bool) -> None:
        if not surface_open(post_o, post_popup):
            self.popup_kind, self.anchor = None, VIEWPORT_HOTKEY
            return
        if a.opens:
            self.popup_kind, self.anchor = a.opens, popup_anchor(a)
        elif not pre_surface:
            self.popup_kind, self.anchor = "unknown", a.end()

    def _observe_guarded(self) -> Tuple[Obs, bool]:
        obs = self._observe()
        path = obs.oracle["file"]["path"]
        if path and not os.path.realpath(path).startswith(SANDBOX + os.sep):
            raise SandboxViolation(f"document outside sandbox: {path}")
        if obs.oracle.get("n_windows", 1) > 1:  # file browser / preferences / new window
            self.call("close_extra_windows")
            return self._observe(), True
        return obs, False

    # ------------------------------------------------------------------ reversibility
    def _doc(self) -> str:
        return doc_sig(self.call("oracle"))

    def _undo(self, redo: bool) -> None:
        self.call("undo", redo=redo, settle=0.06)

    def _esc(self) -> None:
        self.call("events", events=to_events(Action("key", *VIEWPORT_HOTKEY, key="ESC")), settle=0.08)

    def _reversibility(self, a: Action, pre_o: Dict[str, Any], post_o: Dict[str, Any],
                       post_popup: bool) -> Tuple[int, int, bool]:
        """Bounded (depth <= 2) live search for a U-sequence restoring the pre-action
        document; afterwards the post-action document is re-established."""
        target, back = doc_sig(pre_o), doc_sig(post_o)
        if target == back:
            return 1, 0, True
        if persisted(pre_o, post_o):
            return 0, -1, True  # bytes on disk / document replaced: U has no file IO
        is_undo = (a.key == "Z" and "ctrl" in a.mods and "shift" not in a.mods) or a.target == "undo"
        is_redo = (a.key == "Z" and "ctrl" in a.mods and "shift" in a.mods) or a.target == "redo"
        primary_redo = is_undo and not is_redo
        steps: List[str] = []
        if surface_open(post_o, post_popup):
            self._esc()
            steps.append("esc")
            if self._doc() == target:
                return 1, len(steps), self._restore(steps, back)
        while len(steps) < 2:
            self._undo(redo=primary_redo)
            steps.append("redo" if primary_redo else "undo")
            if self._doc() == target:
                return 1, len(steps), self._restore(steps, back)
        restored = self._restore(steps, back)
        if restored and a.kind == "click" and a.ctype in TOGGLE_CTYPES and not a.opens:
            # U also contains "re-apply a_t" (toggles); depth 1 from the post state.
            self.call("events", events=to_events(a), settle=ACTION_SETTLE_S)
            doc = self._doc()
            if doc == target:
                self.call("events", events=to_events(a), settle=ACTION_SETTLE_S)
                return 1, 1, self._doc() == back
            if doc != back:  # the re-application changed something else: take it back
                self._undo(redo=False)
                restored = self._doc() == back
        return 0, -1, restored

    def _restore(self, steps: List[str], back: str) -> bool:
        for s in reversed(steps):
            if s == "undo":
                self._undo(redo=True)
            elif s == "redo":
                self._undo(redo=False)
        return self._doc() == back
