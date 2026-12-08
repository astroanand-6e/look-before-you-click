"""Unit tests for the world-model metrics and the history index (checked against sklearn)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from wm_data import history_index
from wm_metrics import (auroc, cluster_bootstrap, confusion, effect_metrics, fit_temperature, macro_f1,
                        reliability, seed_mean_stat, softmax)

RNG = np.random.default_rng(0)


def test_macro_f1_matches_sklearn_on_present_classes():
    y = RNG.integers(0, 5, 400)
    yhat = np.where(RNG.random(400) < 0.6, y, RNG.integers(0, 5, 400))
    assert macro_f1(y, yhat) == pytest.approx(f1_score(y, yhat, average="macro"))
    y3 = y % 3  # classes 3 and 4 absent from the truth: excluded, not counted as zero
    assert macro_f1(y3, yhat) == pytest.approx(f1_score(y3, yhat, labels=[0, 1, 2], average="macro"))


def test_confusion_matches_sklearn():
    y, yhat = RNG.integers(0, 5, 200), RNG.integers(0, 5, 200)
    assert np.array_equal(confusion(y, yhat), confusion_matrix(y, yhat, labels=range(5)))


def test_auroc_matches_sklearn_with_ties_and_degenerate_cases():
    y = RNG.integers(0, 2, 300)
    s = np.round(RNG.random(300) + 0.3 * y, 1)  # ties on purpose
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(auroc(np.zeros(10), RNG.random(10)))


def test_reliability_perfectly_calibrated_and_overconfident():
    conf = np.full(1000, 0.75)
    correct = np.r_[np.ones(750), np.zeros(250)]
    rel = reliability(conf, correct)
    assert rel["ece"] == pytest.approx(0.0, abs=1e-12)
    assert sum(rel["count"]) == 1000 and rel["count"][7] == 1000
    assert reliability(np.full(100, 0.95), np.zeros(100))["ece"] == pytest.approx(0.95)


def test_temperature_recovers_overconfidence():
    logits = RNG.normal(size=(3000, 5)) * 1.0
    y = np.array([RNG.choice(5, p=p) for p in softmax(logits)])
    t = fit_temperature(logits * 3.0, y)  # logits sharpened 3x -> best temperature near 3
    assert 2.4 < t < 3.7


def test_effect_metrics_bundle_shapes():
    n = 300
    y = RNG.integers(0, 5, n)
    prob = softmax(RNG.normal(size=(n, 5)) + 2 * np.eye(5)[y])
    rev = (RNG.random(n) < 0.8).astype(int)
    m = effect_metrics(y, prob, np.array(["viewport", "menu"] * (n // 2)), rev, RNG.random(n),
                       (RNG.random((n, 8)) < 0.3).astype(int), RNG.random((n, 8)), prob)
    assert set(m["per_ctype_macro_f1"]) == {"viewport", "menu"}
    assert np.array(m["confusion"]).shape == (5, 5) and np.array(m["confusion"]).sum() == n
    assert 0.0 <= m["ece"] <= 1.0 and m["ece_temperature_scaled"] == pytest.approx(m["ece"])
    assert len(m["delta_auroc"]) == 8 and "auroc_state_change" in m["rev"]


def test_cluster_bootstrap_detects_real_difference_and_not_null():
    clusters = np.repeat(np.arange(60), 10)
    y = RNG.integers(0, 2, 600)
    good = [np.where(RNG.random(600) < 0.9, y, 1 - y) for _ in range(3)]
    bad = [np.where(RNG.random(600) < 0.6, y, 1 - y) for _ in range(3)]
    acc = lambda idx, p: float((p[idx] == y[idx]).mean())  # noqa: E731
    res = cluster_bootstrap(seed_mean_stat(acc, good, bad), clusters, n_boot=500)
    assert res["diff"] > 0.2 and res["p_value"] < 0.01 and res["ci95"][0] > 0
    null = cluster_bootstrap(seed_mean_stat(acc, good, good), clusters, n_boot=200)
    assert null["diff"] == 0.0 and null["p_value"] == 1.0


def test_history_index_stays_inside_episode_and_orders_oldest_first():
    episode = np.array([7, 7, 7, 9, 9, 7])
    step = np.array([0, 1, 2, 0, 1, 3])
    h = history_index(episode, step, 2)
    assert h.tolist() == [[-1, -1], [-1, 0], [0, 1], [-1, -1], [-1, 3], [1, 2]]
