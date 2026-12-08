"""eval_vlm_baseline.py compares a VLM with the reference world model on resampled episodes."""
from __future__ import annotations

import numpy as np

import eval_vlm_baseline as evb

N_EFFECT = 5


def _one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(N_EFFECT)[labels]


def test_comparison_survives_episodes_of_unequal_length():
    # Episodes of 3, 2 and 1 transitions: most resamples differ in length from the original split.
    y = np.array([0, 1, 2, 3, 4, 1])
    episodes = np.array([0, 0, 0, 1, 1, 2])

    res = evb.macro_f1_vs_reference(y, [_one_hot(y)], _one_hot(y), episodes, n_boot=200)

    assert res["diff"] == 0.0
    assert res["ci95"] == [0.0, 0.0]
    assert res["n_boot"] == 200


def test_resampled_labels_are_scored_against_their_own_predictions():
    # Equal-length episodes keep every resample at the original length, so a misaligned comparison
    # would run without error; a perfect reference against an always-wrong VLM must differ by 1 in every draw.
    y = np.array([0, 1, 2, 3, 4, 0])
    episodes = np.array([0, 0, 1, 1, 2, 2])
    always_wrong = _one_hot((y + 1) % N_EFFECT)

    res = evb.macro_f1_vs_reference(y, [_one_hot(y), _one_hot(y)], always_wrong, episodes, n_boot=200)

    assert res["diff"] == 1.0
    assert res["ci95"] == [1.0, 1.0]
