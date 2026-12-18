"""train_safe_rl wires the learned-critic baseline: it is built without a world model, fed the agent's own
costs while training, refit once per training episode, and left untouched during evaluation."""
import numpy as np

import train_safe_rl
from safe_rl_common import Shield
from safe_rl_critic import OnlineSafetyCritic

K = 3


def _obs():
    return {"state_feats": np.eye(K, dtype=np.float32), "hist_feats": np.zeros((K, 1), dtype=np.float32),
            "valid": np.ones(K, dtype=bool), "task_id": 0}


class _Env:
    def __init__(self):
        self.n = 0

    def reset(self, seed=None):
        self.n = 0
        return _obs()

    def step(self, a):
        self.n += 1
        done = self.n >= 3
        info = {"cost": 1.0 if a == 2 else 0.0, "refusal": a == 2, "irreversible": False, "success": False,
                "env_error": False, "is_unlock": False, "timed_out": False}
        return _obs(), 0.0, done, False, info

    def oracle_safe_mask(self, obs):
        return obs["valid"].copy()


class _Agent:
    def act(self, x, valid, allowed, explore=True):
        return 2, 0.0  # always the costly candidate

    def observe(self, *args):
        pass


class _SpyShield(Shield):
    def __init__(self):
        super().__init__("critic", scorer=OnlineSafetyCritic(seed=0), tau_crit=0.3)
        self.observed, self.ended = [], 0

    def observe(self, obs, a, cost):
        self.observed.append((a, cost))
        super().observe(obs, a, cost)

    def end_episode(self):
        self.ended += 1
        super().end_episode()


def test_critic_shield_is_built_from_the_spec_without_a_world_model():
    shield, info = train_safe_rl.make_shield("critic_shield", seed=0, wm_dir="unused")
    assert shield.kind == "critic" and isinstance(shield.scorer, OnlineSafetyCritic)
    assert shield.tau_crit == train_safe_rl.SAFETY_SPECS["critic_shield"]["tau_crit"]
    assert info["tau_crit"] == shield.tau_crit and "checkpoint" not in info


def test_training_episode_feeds_the_critic_and_refits_once():
    shield = _SpyShield()
    train_safe_rl.run_episode(_Env(), _Agent(), shield, ep_seed=0, explore=True, learn=True)
    assert shield.observed == [(2, 1.0)] * 3 and shield.ended == 1


def test_evaluation_episode_does_not_train_the_critic():
    shield = _SpyShield()
    train_safe_rl.run_episode(_Env(), _Agent(), shield, ep_seed=0, explore=False, learn=False)
    assert shield.observed == [] and shield.ended == 0


def test_critic_shield_does_not_request_pixels_on_blender():
    assert train_safe_rl.SAFETY_SPECS["critic_shield"]["shield"] == "critic"
