"""Risk-controlling threshold selection.

The contract
------------
Given a confidence score ``s(x)`` and a loss ``l(x) in {0, 1}`` (1 = the
committed answer is wrong), choose a threshold ``lam`` so that

    P( R(lam) <= alpha ) >= 1 - delta,      R(lam) = E[ l | s >= lam ]

where the probability is over the draw of the calibration set.

Method
------
This is Learn-then-Test (Angelopoulos et al., 2021) with an *exact* binomial
upper confidence bound rather than Hoeffding's inequality:

    U(k, n, d) = Beta^{-1}(1 - d; k + 1, n - k)      (Clopper-Pearson upper)

For every candidate threshold on a fixed grid we compute ``k`` wrong and ``n``
committed calibration answers and test ``U(k, n, d) <= alpha``.

The multiplicity over the grid is handled by a **fixed-sequence** walk: test
thresholds from the most restrictive downwards and stop at the first that cannot
be certified. Stopping is what buys the correction — a fixed sequence controls
the family-wise error at ``delta`` without dividing ``delta`` by the grid size,
so the certificate holds at the same level while committing to more questions.
A Bonferroni variant (``correction="bonferroni"``, ``d = delta/|grid|``) is kept
and reported: the coverage gap between the two is the measured price of the
conservative correction.

Why not threshold on a probability and call it calibrated
---------------------------------------------------------
Because a calibrated probability bounds the *marginal* error rate of the score,
not the error rate *conditional on being committed*, and it carries no
finite-sample statement.  Section 4 of the evaluation report measures exactly
this gap against a naive empirical-risk threshold.

Honest caveats (see ``docs/LIMITATIONS.md``)
--------------------------------------------
* The guarantee is marginal over the calibration draw, not per-question and not
  per-subgroup.  Group-conditional coverage is measured, not guaranteed.
* It assumes exchangeability between calibration and deployment.  Under shift we
  report the weighted variant, whose bound is Hoeffding-based and approximate
  once the weights are estimated.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import beta as beta_dist

from certis.logging import get_logger

log = get_logger("certis.risk")


@dataclass(frozen=True, slots=True)
class RiskController:
    """A threshold plus the evidence that produced it."""

    alpha: float
    delta: float
    threshold: float
    n_calib: int
    n_answered: int
    calib_risk: float
    upper_bound: float
    calib_coverage: float
    method: str = "ltt-binomial"

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)

    @property
    def abstains_all(self) -> bool:
        return math.isinf(self.threshold)


def binomial_upper_bound(k: int, n: int, delta: float) -> float:
    """Clopper-Pearson one-sided upper bound on a Bernoulli rate.

    ``k`` failures in ``n`` trials; returns the smallest ``p`` such that the
    probability of observing ``<= k`` failures is at most ``delta``.
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if delta <= 0:
        return 1.0
    if delta >= 1:
        return k / n
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def default_grid(scores: np.ndarray, size: int) -> np.ndarray:
    """Quantile grid over observed scores, plus a sentinel above the maximum.

    A quantile grid spends candidates where the data actually are; grid spacing
    in probability space would waste most candidates in regions no question
    occupies.  The final sentinel makes "abstain on everything" reachable.
    """
    if scores.size == 0:
        return np.array([0.0, 1.0])
    qs = np.linspace(0.0, 1.0, num=size)
    grid = np.unique(np.quantile(scores, qs))
    return np.concatenate([grid, [np.nextafter(np.max(scores), np.inf) + 1.0]])


def _risk_at(scores: np.ndarray, losses: np.ndarray, threshold: float) -> tuple[int, int, float]:
    answered = scores >= threshold
    n = int(answered.sum())
    if n == 0:
        return 0, 0, 0.0
    k = int(losses[answered].sum())
    return k, n, k / n


def select_threshold(
    scores: ArrayLike,
    losses: ArrayLike,
    *,
    alpha: float,
    delta: float,
    grid_size: int = 200,
    min_answered: int = 30,
    correction: str = "bonferroni",
) -> RiskController:
    """Pick the highest-coverage threshold whose risk is certified at ``alpha``.

    ``correction`` controls how the family-wise error over the threshold grid is
    spent:

    * ``"bonferroni"`` (default) tests every threshold at ``delta / |grid|`` and
      keeps the most permissive certified one. The union bound is what makes the
      *selection* valid, not just each individual test.
    * ``"fixed-sequence"`` walks from the most restrictive threshold downwards
      and stops at the first one that cannot be certified, which spends no
      per-threshold penalty. It is kept as a reported alternative: with a
      base-sized reader the top of the score range is thin, so the very first
      test is also the least powered, and the walk can stop early.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and losses {y.shape} disagree")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    grid = default_grid(s, grid_size)
    if correction not in {"fixed-sequence", "bonferroni"}:
        raise ValueError(f"unknown correction {correction!r}")
    per_test_delta = delta / max(len(grid), 1) if correction == "bonferroni" else delta

    chosen: RiskController | None = None
    # Fixed-sequence walks restrictive -> permissive and stops at the first
    # failure; Bonferroni walks permissive -> restrictive and keeps the first
    # feasible point.
    order = grid[::-1] if correction == "fixed-sequence" else grid
    for threshold in order:
        k, n, risk = _risk_at(s, y, float(threshold))
        if n < min_answered:
            continue
        bound = binomial_upper_bound(k, n, per_test_delta)
        feasible = bound <= alpha
        if correction == "fixed-sequence":
            if not feasible:
                break
            chosen = RiskController(
                alpha=alpha,
                delta=delta,
                threshold=float(threshold),
                n_calib=int(s.size),
                n_answered=n,
                calib_risk=risk,
                upper_bound=bound,
                calib_coverage=n / s.size,
                method=f"ltt-binomial-{correction}",
            )
            continue
        if not feasible:
            continue
        chosen = RiskController(
            alpha=alpha,
            delta=delta,
            threshold=float(threshold),
            n_calib=int(s.size),
            n_answered=n,
            calib_risk=risk,
            upper_bound=bound,
            calib_coverage=n / s.size,
            method=f"ltt-binomial-{correction}",
        )
        break

    if chosen is None:
        log.warning("risk.no_feasible_threshold", alpha=alpha, delta=delta, n_calib=int(s.size))
        return RiskController(
            alpha=alpha,
            delta=delta,
            threshold=math.inf,
            n_calib=int(s.size),
            n_answered=0,
            calib_risk=0.0,
            upper_bound=0.0,
            calib_coverage=0.0,
        )
    log.info(
        "risk.selected",
        alpha=alpha,
        threshold=chosen.threshold,
        bound=round(chosen.upper_bound, 4),
        coverage=round(chosen.calib_coverage, 3),
    )
    return chosen


def select_threshold_weighted(
    scores: ArrayLike,
    losses: ArrayLike,
    weights: ArrayLike,
    *,
    alpha: float,
    delta: float,
    grid_size: int = 200,
    min_answered: int = 30,
) -> RiskController:
    """Weighted variant for covariate shift.

    The weighted risk estimates the target risk under density-ratio weights.
    The bound is Hoeffding's with an effective sample size
    ``n_eff = (sum w)^2 / sum w^2``, which is conservative; unlike the binomial
    bound it is *approximate* because the weights are estimated, not known.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if not (s.shape == y.shape == w.shape):
        raise ValueError("scores, losses and weights must have identical shapes")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")

    grid = default_grid(s, grid_size)
    per_test_delta = delta / max(len(grid), 1)
    chosen: RiskController | None = None
    for threshold in grid:
        answered = s >= threshold
        n = int(answered.sum())
        if n < min_answered:
            continue
        w_a = w[answered]
        w_sum = float(w_a.sum())
        if w_sum <= 0:
            continue
        risk = float((w_a * y[answered]).sum() / w_sum)
        n_eff = (w_sum**2) / float((w_a**2).sum())
        bound = risk + math.sqrt(math.log(1.0 / per_test_delta) / (2.0 * max(n_eff, 1.0)))
        if bound > alpha:
            continue
        chosen = RiskController(
            alpha=alpha,
            delta=delta,
            threshold=float(threshold),
            n_calib=int(s.size),
            n_answered=n,
            calib_risk=risk,
            upper_bound=float(bound),
            calib_coverage=n / s.size,
            method="ltt-weighted-hoeffding",
        )
        break

    if chosen is None:
        return RiskController(
            alpha=alpha,
            delta=delta,
            threshold=math.inf,
            n_calib=int(s.size),
            n_answered=0,
            calib_risk=0.0,
            upper_bound=0.0,
            calib_coverage=0.0,
            method="ltt-weighted-hoeffding",
        )
    return chosen


# --- baselines -------------------------------------------------------------


def naive_threshold(
    scores: ArrayLike,
    losses: ArrayLike,
    *,
    alpha: float,
    grid_size: int = 200,
    min_answered: int = 30,
) -> RiskController:
    """Empirical-risk threshold: no finite-sample correction.

    This is the common practice ("tune the threshold until validation error is
    under target").  It is included so the evaluation can show how often it
    actually honours the target on held-out data.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    grid = default_grid(s, grid_size)
    for threshold in grid:
        _k, n, risk = _risk_at(s, y, float(threshold))
        if n < min_answered or risk > alpha:
            continue
        return RiskController(
            alpha=alpha,
            delta=0.0,
            threshold=float(threshold),
            n_calib=int(s.size),
            n_answered=n,
            calib_risk=risk,
            upper_bound=risk,
            calib_coverage=n / s.size,
            method="naive-empirical",
        )
    return RiskController(
        alpha=alpha,
        delta=0.0,
        threshold=math.inf,
        n_calib=int(s.size),
        n_answered=0,
        calib_risk=0.0,
        upper_bound=0.0,
        calib_coverage=0.0,
        method="naive-empirical",
    )


def fixed_threshold(
    threshold: float, *, alpha: float, delta: float, n_calib: int = 0
) -> RiskController:
    """A hard-coded threshold — the 'just use 0.5' baseline."""
    return RiskController(
        alpha=alpha,
        delta=delta,
        threshold=float(threshold),
        n_calib=n_calib,
        n_answered=0,
        calib_risk=float("nan"),
        upper_bound=float("nan"),
        calib_coverage=float("nan"),
        method="fixed",
    )


def quantile_threshold(
    scores: ArrayLike, *, coverage: float, alpha: float, delta: float
) -> RiskController:
    """Threshold chosen for a target *coverage* rather than a target risk."""
    s = np.asarray(scores, dtype=np.float64)
    q = float(np.quantile(s, 1.0 - coverage))
    return RiskController(
        alpha=alpha,
        delta=delta,
        threshold=q,
        n_calib=int(s.size),
        n_answered=0,
        calib_risk=float("nan"),
        upper_bound=float("nan"),
        calib_coverage=coverage,
        method="quantile-coverage",
    )


# --- measurement -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    alpha: float
    threshold: float
    n: int
    coverage: float
    risk: float
    n_answered: int
    n_wrong: int
    selective_accuracy: float


def operating_point(
    scores: ArrayLike,
    losses: ArrayLike,
    threshold: float,
    *,
    alpha: float,
) -> OperatingPoint:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    answered = s >= threshold
    n = int(answered.sum())
    n_wrong = int(y[answered].sum()) if n else 0
    risk = (n_wrong / n) if n else float("nan")
    return OperatingPoint(
        alpha=alpha,
        threshold=float(threshold),
        n=int(s.size),
        coverage=n / s.size if s.size else float("nan"),
        risk=risk,
        n_answered=n,
        n_wrong=n_wrong,
        selective_accuracy=1.0 - risk if n else float("nan"),
    )


def risk_coverage_curve(
    scores: ArrayLike, losses: ArrayLike, points: int = 100
) -> dict[str, list[float]]:
    """Risk as a function of coverage, sweeping the threshold downward."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    if s.size == 0:
        return {"coverage": [], "risk": []}
    order = np.argsort(-s)
    s[order]
    y_sorted = y[order]
    cum_wrong = np.cumsum(y_sorted)
    coverages = np.linspace(0.01, 1.0, num=points)
    risks: list[float] = []
    covs: list[float] = []
    for c in coverages:
        n = max(1, round(c * s.size))
        covs.append(n / s.size)
        risks.append(float(cum_wrong[n - 1] / n))
    return {"coverage": covs, "risk": risks}


def aurc(scores: ArrayLike, losses: ArrayLike) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    curve = risk_coverage_curve(scores, losses, points=200)
    if not curve["coverage"]:
        return float("nan")
    return float(np.trapezoid(curve["risk"], curve["coverage"]))


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI for any statistic of a 1-D sample."""
    values = np.asarray(values)
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = np.array([statistic(values[i]) for i in idx])
    lo = float(np.quantile(stats, (1 - level) / 2))
    hi = float(np.quantile(stats, 1 - (1 - level) / 2))
    return lo, hi


def clopper_pearson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact interval for a binomial proportion (used for guarantee coverage)."""
    if n == 0:
        return (0.0, 1.0)
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))
    return (lo, hi)
