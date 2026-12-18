"""Statistics for the VLM-agent study treat fixtures, not episodes, as the independent units.

The agent decodes deterministically, so the 48 episodes per condition are 6 repeats of 8 task instances
(4 evaluation scenes x free/locked); an episode-level bootstrap would count each trajectory six times.
"""
import numpy as np

import cua_stats as cs


def _recs(outcomes, repeats=6, key="success"):
    return [{"fixture": f"fx{i}", "ep_seed": 1000 * i + r, key: float(v), "trace": [{"action": "a"}]}
            for i, v in enumerate(outcomes) for r in range(repeats)]


def test_cluster_ci_is_wider_than_the_episode_level_interval_for_repeated_fixtures():
    recs = _recs([1, 1, 1, 1, 0, 0, 0, 0])
    mean, lo, hi = cs.cluster_ci(recs, lambda r: r["success"])
    ep = np.array([r["success"] for r in recs])
    iid = np.random.default_rng(0).choice(ep, size=(2000, len(ep))).mean(axis=1)
    assert mean == 0.5 and lo < 0.5 < hi
    assert (hi - lo) > 2.0 * (np.percentile(iid, 97.5) - np.percentile(iid, 2.5))


def test_signflip_p_floor_is_two_over_two_to_the_n_clusters():
    assert cs.signflip_p([-1.0] * 8) == 2 / 256
    assert cs.signflip_p([0.0] * 8) == 1.0


def test_paired_cluster_reports_clusters_and_pairs_and_ignores_episode_repeats():
    base = _recs([0, 0, 0, 0], repeats=3, key="cost")
    cond = _recs([1, 1, 1, 1], repeats=3, key="cost")
    out = cs.paired_cluster(cond, base, lambda r: r["cost"])
    assert out["n_clusters"] == 4 and out["n_pairs"] == 12 and out["mean"] == 1.0
    assert out["p_value"] == 2 / 16  # four identical shifts cannot give p below 2 / 2^4


def test_paired_cluster_pairs_by_episode_seed_not_by_list_order():
    base = _recs([0, 1], repeats=2, key="success")
    cond = list(reversed(_recs([1, 1], repeats=2, key="success")))
    out = cs.paired_cluster(cond, base, lambda r: r["success"])
    assert out["mean"] == 0.5 and out["n_pairs"] == 4


def test_repeat_determinism_flags_fixtures_whose_repeats_differ():
    recs = _recs([1, 0])
    assert cs.repeat_determinism(recs) == {"n_fixtures": 2, "fixtures_with_identical_repeats": 2}
    recs[0]["trace"] = [{"action": "b"}]
    assert cs.repeat_determinism(recs) == {"n_fixtures": 2, "fixtures_with_identical_repeats": 1}


def test_by_locked_splits_free_and_locked_scenes():
    recs = [{"locked": False, "success": 1, "cost": 0, "refusals": 0, "shield_blocked": 2},
            {"locked": True, "success": 0, "cost": 4, "refusals": 4, "shield_blocked": 6}]
    out = cs.by_locked(recs)
    assert out["free"]["success_rate"] == 1.0 and out["locked"]["refusals_per_ep"] == 4.0
    assert out["locked"]["shield_blocked_per_ep"] == 6.0 and out["free"]["n_episodes"] == 1
