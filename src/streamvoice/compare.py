"""Is the new setting really better, or is the difference noise?

Two checks that come up every time a voice pipeline changes:

- ``paired_bootstrap`` compares two settings measured on the same items and
  says "B better", "A better" or "tie". A win needs the whole confidence
  interval on one side of zero, so a small sample or a small difference comes
  out as a tie instead of a headline.
- ``cohen_kappa`` measures how well two raters agree beyond chance, for example
  an automatic label against people who listened to the same calls. Check it
  before trusting the automatic one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence, Tuple

import numpy as np

__all__ = ["PairedResult", "cohen_kappa", "paired_bootstrap"]

DEFAULT_RESAMPLES = 10_000
MIN_RESAMPLES = 100
BATCH_ROWS = 1_000  # resamples drawn at once; bounds memory to BATCH_ROWS x items
DEFAULT_ALPHA = 0.05


@dataclass(frozen=True)
class PairedResult:
    """Setting B compared with setting A on the same items.

    ``mean_diff`` is B minus A. ``ci_low`` and ``ci_high`` bound the mean
    difference with probability ``1 - alpha``. ``verdict`` is ``"B better"``,
    ``"A better"`` or ``"tie"``.
    """

    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    verdict: str


def _paired_arrays(a: Sequence[float], b: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.ndim != 1 or xb.ndim != 1:
        raise ValueError("a and b must be one-dimensional")
    if xa.size != xb.size:
        raise ValueError(f"a and b must be paired item by item: {xa.size} vs {xb.size}")
    if xa.size < 2:
        raise ValueError("need at least 2 paired items")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError("a and b must contain only finite numbers")
    return xa, xb


def _verdict(low: float, high: float, lower_is_better: bool) -> str:
    if high < 0.0:
        return "B better" if lower_is_better else "A better"
    if low > 0.0:
        return "A better" if lower_is_better else "B better"
    return "tie"


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    lower_is_better: bool = True,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> PairedResult:
    """Compare B with A where ``a[i]`` and ``b[i]`` were measured on the same item.

    Pairing is the point: utterances differ from each other far more than two
    settings do, and taking the difference per item cancels that out. The
    interval is a percentile bootstrap over items, so it assumes nothing about
    the shape of the distribution. ``seed`` makes the interval reproducible.
    """
    if resamples < MIN_RESAMPLES:
        raise ValueError(f"resamples must be at least {MIN_RESAMPLES}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    xa, xb = _paired_arrays(a, b)
    diffs = xb - xa
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, BATCH_ROWS):
        stop = min(start + BATCH_ROWS, resamples)
        picks = rng.integers(0, diffs.size, size=(stop - start, diffs.size))
        means[start:stop] = diffs[picks].mean(axis=1)
    low, high = (float(q) for q in np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0]))
    return PairedResult(
        n=int(diffs.size),
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        mean_diff=float(diffs.mean()),
        ci_low=low,
        ci_high=high,
        verdict=_verdict(low, high, lower_is_better),
    )


def cohen_kappa(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    """Agreement of two raters on the same items, corrected for chance.

    1.0 is perfect agreement. 0.0 is what two raters reach by guessing with
    their own label frequencies; below 0 is worse than that. If both raters
    gave every item one and the same label, they agree perfectly and the
    result is 1.0.
    """
    labels_a = list(rater_a)
    labels_b = list(rater_b)
    if len(labels_a) != len(labels_b):
        raise ValueError(f"raters must label the same items: {len(labels_a)} vs {len(labels_b)}")
    if not labels_a:
        raise ValueError("need at least 1 rated item")
    n = len(labels_a)
    observed = sum(x == y for x, y in zip(labels_a, labels_b)) / n
    expected = sum(
        (labels_a.count(label) / n) * (labels_b.count(label) / n)
        for label in set(labels_a) | set(labels_b)
    )
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)
