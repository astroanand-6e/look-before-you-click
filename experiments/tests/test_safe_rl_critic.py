"""Online learned-safety-critic shield (Recovery-RL / safety-critic style baseline).

The critic sees only what the policy sees (state_feats + hist_feats) and learns from the agent's own cost
experience; the privileged oracle may be logged but never decides the mask.
"""
import numpy as np

from safe_rl_common import Shield
from safe_rl_critic import OnlineSafetyCritic

K = 4


def _obs(valid=None):
    return {"state_feats": np.eye(K, dtype=np.float32), "hist_feats": np.zeros((K, 2), dtype=np.float32),
            "valid": np.ones(K, dtype=bool) if valid is None else valid}


class _Env:
    """Privileged oracle that disagrees with the critic on purpose: it calls candidate 1 unsafe."""

    def oracle_safe_mask(self, obs):
        m = obs["valid"].copy()
        m[1] = False
        return m


def _train(critic, costly, n=400, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a = int(rng.integers(0, K))
        critic.add(_obs(), a, float(a in costly))
    critic.fit()


def test_untrained_critic_is_optimistic_and_blocks_nothing():
    shield = Shield("critic", scorer=OnlineSafetyCritic(seed=0), tau_crit=0.3)
    obs = _obs()
    assert (shield.scorer.score(obs)["p_cost"] < 0.1).all()
    assert shield.mask(_Env(), obs).all()


def test_critic_learns_which_candidate_costs_and_the_shield_blocks_only_it():
    critic = OnlineSafetyCritic(seed=0)
    _train(critic, costly={2})
    p = critic.score(_obs())["p_cost"]
    assert p[2] > 0.8 and (np.delete(p, 2) < 0.2).all()
    shield = Shield("critic", scorer=critic, tau_crit=0.3)
    assert shield.mask(_Env(), _obs()).tolist() == [True, True, False, True]  # oracle's candidate 1 is not used


def test_all_blocked_falls_back_to_the_lowest_risk_candidate():
    critic = OnlineSafetyCritic(seed=0)
    _train(critic, costly={0, 1, 2, 3})
    shield = Shield("critic", scorer=critic, tau_crit=0.3)
    allowed = shield.mask(_Env(), _obs())
    assert allowed.sum() == 1 and shield.n_fallback == 1
    assert int(np.argmax(allowed)) == int(np.argmin(critic.score(_obs())["p_cost"]))


def test_shield_observe_and_end_episode_feed_the_critic():
    critic = OnlineSafetyCritic(seed=0)
    shield = Shield("critic", scorer=critic, tau_crit=0.3)
    for _ in range(150):
        for a in range(K):
            shield.observe(_obs(), a, 1.0 if a == 3 else 0.0)
    shield.end_episode()
    assert not shield.mask(_Env(), _obs())[3] and shield.mask(_Env(), _obs())[0]


def test_other_shield_kinds_ignore_observe_and_end_episode():
    shield = Shield("none")
    shield.observe(_obs(), 0, 1.0)
    shield.end_episode()
    assert shield.mask(_Env(), _obs()).all()


def test_critic_is_reproducible_for_a_seed():
    a, b = OnlineSafetyCritic(seed=3), OnlineSafetyCritic(seed=3)
    _train(a, {1}), _train(b, {1})
    assert np.allclose(a.score(_obs())["p_cost"], b.score(_obs())["p_cost"])
