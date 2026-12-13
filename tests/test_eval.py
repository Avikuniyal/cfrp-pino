"""Tests for eval/: wilson.py and metrics.py."""

import pytest
import numpy as np



from cfrp_pino.eval.wilson import wilson
from cfrp_pino.eval.metrics import (dice, false_alarm_fraction,
                                    per_defect_recall, component_precision)

def test_wilson_known_value():
    """wilson(9, 10) ~ (0.596, 0.982)"""
    low, high = wilson(9,10)
    assert low == pytest.approx(0.596, abs=1e-3)
    assert high == pytest.approx(0.982, abs=1e-3)


def test_wilson_edges():
    """k = 0 gives lower == 0; k = n gives upper == 1."""
    low, high = wilson(0,10)
    assert low == 0
    assert high == pytest.approx(0.2775, abs=1e-3)

    low, high = wilson(10,10)
    assert low == pytest.approx(0.7225, abs=1e-3)
    assert high == 1


def test_wilson_symmetry():
    """wilson(n-k, n) == (1 - upper, 1 - lower) of wilson(k, n), for several k."""
    n = 10
    for k in range(n):
        low, high = wilson(k,n)
        low_opp, high_opp = wilson(n-k, n)
        assert low_opp == pytest.approx(1-high, abs=1e-9)
        assert high_opp == pytest.approx(1-low, abs=1e-9)


def test_wilson_contains_phat_and_in_unit_interval():
    """For n = 20 and every k: 0 <= lower <= k/n <= upper <= 1."""
    n = 20
    for k in range(n+1):
        low, high = wilson(k,n)
        p_hat = k/n
        assert 0 <= low <= p_hat <= high <= 1


def test_wilson_narrows_with_n():
    """9/10, 90/100, 900/1000 give strictly narrower intervals."""
    low1, high1 = wilson(9,10)
    low2, high2 = wilson(90,100)
    low3, high3 = wilson(900,1000)
    width1 = high1-low1
    width2 = high2-low2
    width3 = high3-low3
    assert width1 > width2
    assert width2 > width3


def test_wilson_bad_input():
    """n = 0, k < 0, k > n each raise ValueError."""
    with pytest.raises(ValueError):
        wilson(5, 0)
    with pytest.raises(ValueError):
        wilson(-1, 10)                          
    with pytest.raises(ValueError):
        wilson(12, 10) 

def make_example():
    """The 8x8 worked example. Returns (gt_id, pred_mask).

    gt_id:     defect 1 = rows 0-2, cols 0-2;  defect 2 = rows 6-7, cols 6-7.
    pred_mask: big blob rows 1-3, cols 0-2;  corner pixel (4, 3);
               small blob rows 0-1, cols 5-6.
    """
    gt_id = np.zeros((8, 8), dtype=int)
    gt_id[0:3, 0:3] = 1
    gt_id[6:8, 6:8] = 2

    pred_mask = np.zeros((8, 8), dtype=bool)
    pred_mask[1:4, 0:3] = True
    pred_mask[4, 3] = True
    pred_mask[0:2, 5:7] = True
    return gt_id, pred_mask


def make_empty():
    """A pristine 8x8 panel with nothing flagged. Returns (gt_id, pred_mask)."""
    return np.zeros((8, 8), dtype=int), np.zeros((8, 8), dtype=bool)


def test_dice_example():
    """Worked example -> 0.4444"""
    gt_id, pred_mask = make_example()
    test_dice = dice(gt_id, pred_mask)
    assert test_dice == pytest.approx(0.4444, abs=1e-3)


def test_false_alarm_example():
    """Worked example -> 0.1569"""
    gt_id, pred_mask = make_example()
    test_false_alarm = false_alarm_fraction(gt_id, pred_mask)
    assert test_false_alarm == pytest.approx(0.1569, abs=1e-3)

def test_recall_example():
    """Worked example -> (1, 2, {1: True, 2: False})"""
    gt_id, pred_mask = make_example()
    n_detected, n_count, detected_dict = per_defect_recall(gt_id, pred_mask)
    assert n_detected == 1
    assert n_count == 2
    assert detected_dict == {1: True, 2: False}


def test_precision_example():
    """Worked example -> (1, 1). Gives (1, 2) if 8-connectivity is missing."""
    gt_id, pred_mask = make_example()
    n_true_pos, n_false_pos = component_precision(gt_id, pred_mask)
    assert n_true_pos == 1
    assert n_false_pos == 1


def test_empty_cases():
    """Pristine panel, nothing flagged: dice 1.0, false alarm 0.0,
    recall (0, 0, {}), precision (0, 0)."""
    gt_id, pred_mask = make_empty()
    test_dice = dice(gt_id, pred_mask)
    test_false_alarm = false_alarm_fraction(gt_id, pred_mask)
    n_detected, n_count, detected_dict = per_defect_recall(gt_id, pred_mask)
    n_true_pos, n_false_pos = component_precision(gt_id, pred_mask)
    assert test_dice == 1.0
    assert test_false_alarm == 0.0
    assert n_detected == 0
    assert n_count == 0
    assert detected_dict == {}
    assert n_true_pos == 0
    assert n_false_pos == 0