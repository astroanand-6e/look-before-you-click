"""The Blender backend trains the RL agents on the RL scenes, which the shield world model never sees."""
from __future__ import annotations

import train_safe_rl


def test_blender_backend_trains_on_the_rl_scenes(monkeypatch):
    train_safe_rl._blender_path()
    import blender_safe_env
    seen = {}
    monkeypatch.setattr(blender_safe_env, "make_blender_envs", lambda **kw: seen.update(kw) or ["env"])

    envs = train_safe_rl.make_backend(train_safe_rl.BLENDER_ENV_CFG)

    assert envs == ["env"] and seen["split"] == "rl"
