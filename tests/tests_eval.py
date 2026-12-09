"""Tests for eval/: wilson.py and metrics.py."""

import pytest

from cfrp_pino.eval.wilson import wilson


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