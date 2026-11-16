import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.bench.stats import (bootstrap_ci, mcnemar_exact, paired_diff_ci, paired_ratio_ci, percentiles,
                              shapley)


def test_bootstrap_degenerate_and_deterministic():
    assert bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in bootstrap_ci([]))
    a = bootstrap_ci([0, 1] * 20, seed=7)
    assert a == bootstrap_ci([0, 1] * 20, seed=7)
    assert a[0] == 0.5 and a[1] < 0.5 < a[2]


def test_paired_diff_sign_and_zero():
    assert paired_diff_ci([0, 0, 0], [1, 1, 1])[0] == 1.0
    assert paired_diff_ci([1, 0, 1, 0], [1, 0, 1, 0]) == (0.0, 0.0, 0.0)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert math.isclose(mcnemar_exact(0, 6), 2 * 0.5 ** 6)
    assert mcnemar_exact(3, 3) == 1.0


def test_shapley_additive_and_interaction_games():
    w = {"a": 1.0, "b": 2.0, "c": 0.5}
    phi = shapley(lambda s: sum(w[x] for x in s), ["a", "b", "c"])
    assert all(math.isclose(phi[k], w[k]) for k in w)
    phi = shapley(lambda s: 1.0 if {"a", "b"} <= s else 0.0, ["a", "b", "c"])
    assert math.isclose(phi["a"], 0.5) and math.isclose(phi["b"], 0.5) and phi["c"] == 0.0
    assert math.isclose(sum(phi.values()), 1.0)          # efficiency: sums to v(N) - v(empty)


def test_percentiles():
    p = percentiles(list(range(1, 101)))
    assert p["p50"] == 50.5 and p["p95"] > 94 and p["p99"] > 98


MS = [120.0, 80.5, 300.0, 95.0]


def test_paired_ratio_ci_is_one_for_identical_arms():
    assert paired_ratio_ci(MS, list(MS), seed=0) == (1.0, 1.0, 1.0)


def test_paired_ratio_ci_halves_when_b_is_half_a():
    assert paired_ratio_ci(MS, [x / 2 for x in MS], seed=0) == (0.5, 0.5, 0.5)
    # ratios spread around one half: their median, a CI around it, the same interval again
    a = MS * 10
    b = [x * f for x, f in zip(a, [0.4, 0.45, 0.5, 0.55, 0.6] * 8)]
    got = paired_ratio_ci(a, b, seed=0)
    assert got[0] == pytest.approx(0.5) and got[1] < 0.5 < got[2]
    assert got == paired_ratio_ci(a, b, seed=0, n_boot=10_000)


def test_paired_ratio_ci_is_the_median_ratio_with_a_seeded_interval():
    skewed = paired_ratio_ci([10.0] * 10, [5.0] * 9 + [50.0], seed=0)    # ratios: nine 0.5, one 5.0
    assert skewed[0] == 0.5                                                # the median; the mean is 0.95
    a = [40.0 + 3.0 * i for i in range(30)]
    b = [x * (0.45 + (i * 0.6180339887) % 0.4) for i, x in enumerate(a, 1)]   # 30 distinct ratios
    golden = (0.66559480225, 0.5918327231499995, 0.7205098304999995)
    assert paired_ratio_ci(a, b, seed=0) == pytest.approx(golden, rel=1e-12)
    # At 10,000 resamples the percentiles of a median over 30 points sit on the same few values
    # whatever the seed; at 1,000 the seed shows, and so does n_boot itself.
    fewer = paired_ratio_ci(a, b, seed=0, n_boot=1_000)
    assert fewer[1:] != paired_ratio_ci(a, b, seed=1, n_boot=1_000)[1:] and fewer[1:] != golden[1:]


def test_paired_ratio_ci_at_1000_resamples_pins_the_seed():
    a = [40.0 + 3.0 * i for i in range(30)]
    b = [x * (0.45 + (i * 0.6180339887) % 0.4) for i, x in enumerate(a, 1)]
    golden = (0.66559480225, 0.5910196609999989, 0.71969676835)        # seed 0 at 1,000: seed 1 differs here
    assert paired_ratio_ci(a, b, seed=0, n_boot=1_000) == pytest.approx(golden, rel=1e-12)
    assert paired_ratio_ci(a, b, seed=1, n_boot=1_000)[1:] != pytest.approx(golden[1:], rel=1e-9)
    assert paired_ratio_ci(a, b, seed=0, n_boot=1_000) == paired_ratio_ci(a, b, seed=0, n_boot=1_000)


def test_paired_ratio_ci_refuses_unpaired_rows_and_a_zero_baseline():
    with pytest.raises(ValueError, match="not paired"):
        paired_ratio_ci([1.0, 2.0], [1.0], seed=0)
    with pytest.raises(ValueError, match="undefined"):        # a rerank: none span rounds to 0.0 ms
        paired_ratio_ci([10.0, 0.0], [5.0, 1.0], seed=0)
    assert all(math.isnan(x) for x in paired_ratio_ci([], [], seed=0))   # no rows: nan, as bootstrap_ci
