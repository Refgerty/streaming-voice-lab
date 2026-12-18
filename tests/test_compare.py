import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamvoice import cohen_kappa, paired_bootstrap  # noqa: E402


def test_identical_settings_are_a_tie():
    a = [40.0, 52.0, 38.0, 61.0, 45.0]
    result = paired_bootstrap(a, list(a))
    assert result.mean_diff == 0.0
    assert result.ci_low == 0.0 and result.ci_high == 0.0
    assert result.verdict == "tie"


def test_clear_improvement_on_every_item_is_a_win():
    rng = np.random.default_rng(1)
    a = rng.uniform(30.0, 90.0, size=30)
    b = a - 10.0 + rng.normal(0.0, 1.0, size=30)
    result = paired_bootstrap(a, b)
    assert result.verdict == "B better"
    assert result.ci_high < 0.0
    assert -11.5 < result.mean_diff < -8.5


def test_pairing_finds_a_difference_smaller_than_the_spread_between_items():
    # Items differ by tens of ms, the settings by 2 ms: only the per-item
    # difference makes that visible.
    rng = np.random.default_rng(2)
    a = rng.uniform(30.0, 300.0, size=40)
    b = a - 2.0 + rng.normal(0.0, 0.5, size=40)
    result = paired_bootstrap(a, b)
    assert result.verdict == "B better"
    assert abs(result.mean_b - result.mean_a) < np.std(a) / 10


def test_small_noisy_sample_is_a_tie_not_a_win():
    rng = np.random.default_rng(3)
    a = rng.uniform(30.0, 60.0, size=6)
    b = a - 1.0 + rng.normal(0.0, 6.0, size=6)
    result = paired_bootstrap(a, b)
    assert result.verdict == "tie"
    assert result.ci_low < 0.0 < result.ci_high


def test_higher_is_better_flips_the_verdict():
    a = [0.70, 0.72, 0.68, 0.71, 0.69, 0.73]
    b = [x + 0.10 for x in a]
    assert paired_bootstrap(a, b, lower_is_better=True).verdict == "A better"
    assert paired_bootstrap(a, b, lower_is_better=False).verdict == "B better"


def test_same_seed_gives_the_same_interval():
    a = [1.0, 4.0, 2.0, 8.0, 5.0, 7.0]
    b = [1.5, 3.0, 2.5, 6.0, 5.5, 6.0]
    assert paired_bootstrap(a, b, seed=11) == paired_bootstrap(a, b, seed=11)


@pytest.mark.parametrize(
    "a, b",
    [
        ([1.0, 2.0], [1.0]),
        ([1.0], [2.0]),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([[1.0, 2.0]], [[1.0, 2.0]]),
    ],
)
def test_rejects_unpaired_or_invalid_input(a, b):
    with pytest.raises(ValueError):
        paired_bootstrap(a, b)


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0, 2.0], resamples=10)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0, 2.0], alpha=1.0)


def test_kappa_perfect_agreement():
    labels = ["click", "clean", "clean", "click", "clean"]
    assert cohen_kappa(labels, list(labels)) == pytest.approx(1.0)


def test_kappa_known_value():
    # Both yes 20, A yes and B no 5, A no and B yes 10, both no 15 (n = 50).
    # Observed agreement 0.70, chance 0.5 * 0.6 + 0.5 * 0.4 = 0.50, kappa 0.40.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_is_zero_when_one_rater_carries_no_information():
    a = ["yes"] * 10 + ["no"] * 10
    b = ["yes", "no"] * 10
    assert cohen_kappa(a, b) == pytest.approx(0.0)


def test_kappa_one_label_everywhere_is_full_agreement():
    assert cohen_kappa(["ok"] * 4, ["ok"] * 4) == 1.0


def test_kappa_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohen_kappa([], [])
