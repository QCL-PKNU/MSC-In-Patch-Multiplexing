"""Fixed-N sufficient statistics for the full-layout publication experiment.

No sampling, decoder, model, network, plotting, or AI calls occur in this module.
The primary intervals are the existing CP + fixed-range Hoeffding intervals.
Only beta-quantile numerical validation/fallback and streaming aggregation are
new. Old observations may inform a fixed sample plan but are never pooled here.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta


COUNTS = ("n", "k", "errors", "sum_q", "sum_t", "sum_q2", "sum_t2", "sum_qA", "sum_tA")
BOUNDS = ("q_min", "q_max", "t_min", "t_max")
INTERVAL_METHOD = "pointwise 95% exact-binomial CP + fixed-range Hoeffding; delta SE supplemental"
COMPARISON_METHOD = "pointwise conservative 95%: four-event Bonferroni, CP + fixed-range Hoeffding"


def _beta_tail_quantile(tail_probability: float, a: int, b: int, *, upper: bool) -> float:
    """Invert a beta tail, checking the fast inverse before accepting it.

    Some large, highly asymmetric shape combinations return an invalid ppf in
    the deployed SciPy. The CDF/SF residual check catches this without changing
    the target distribution or tail probability. The fallback solves the same
    monotone CDF/SF equation with a bracketed root finder.
    """
    q = float(tail_probability)
    if not (0 < q < .5 and a > 0 and b > 0):
        raise ValueError("A beta-tail quantile requires 0 < q < 0.5 and positive shapes")
    target = beta.sf if upper else beta.cdf
    inverse = beta.isf if upper else beta.ppf
    candidate = float(inverse(q, a, b))
    tolerance = max(5e-12, q * 2e-8)

    def valid(x):
        return (math.isfinite(x) and 0 < x < 1
                and abs(float(target(x, a, b)) - q) <= tolerance)

    if not valid(candidate):
        candidate = float(brentq(lambda x: float(target(x, a, b)) - q,
                                 0., 1., xtol=np.finfo(float).tiny,
                                 rtol=8 * np.finfo(float).eps, maxiter=512))
        if not valid(candidate):
            raise ArithmeticError(("Beta-tail inversion residual", q, a, b, upper, candidate))
    # Round outward by one representable float, rather than into the interval.
    return float(np.nextafter(candidate, 1. if upper else 0.))


def interval(n: int, k: int, delta: float = .05) -> tuple[float, float]:
    """Two-sided fixed-N Clopper-Pearson interval for a Bernoulli rate."""
    n, k = int(n), int(k)
    if not (n > 0 and 0 <= k <= n and 0 < delta < 1):
        raise ValueError(("Invalid binomial interval inputs", n, k, delta))
    tail = delta / 2
    # Closed forms avoid cancellation for the all-failure/all-success cases.
    if k == 0:
        return 0., float(-math.expm1(math.log(tail) / n))
    if k == n:
        return float(math.exp(math.log(tail) / n)), 1.
    lower = _beta_tail_quantile(tail, k, n-k+1, upper=False)
    upper = _beta_tail_quantile(tail, k+1, n-k, upper=True)
    if not (0 < lower <= k/n <= upper < 1):
        raise ArithmeticError(("Invalid CP interval order", n, k, delta, lower, upper))
    return lower, upper


def empty_stats(*, q_min: int, q_max: int, t_min: int, t_max: int) -> dict:
    result = dict.fromkeys(COUNTS, 0)
    result.update(q_min=int(q_min), q_max=int(q_max), t_min=int(t_min), t_max=int(t_max))
    if not (0 < result["q_min"] <= result["q_max"]
            and 0 < result["t_min"] <= result["t_max"]):
        raise ValueError("Use the predeclared positive circuit-wide resource bounds")
    return result


def _integer_sum(values: np.ndarray, *, square: bool = False) -> int:
    """Accumulate exactly, including when the eventual total exceeds int64."""
    if not values.size:
        return 0
    maximum = int(values.max())
    bound = maximum * maximum if square else maximum
    if bound * values.size <= np.iinfo(np.int64).max:
        values = values.astype(np.int64, copy=False)
        return int(np.sum(values * values if square else values, dtype=np.int64))
    return sum(int(x) ** 2 if square else int(x) for x in values)


def block_stats(qr, rounds, accepted, errors=None, *, q_min, q_max, t_min, t_max) -> dict:
    """Compute immutable block sufficient statistics from a finished ledger.

    qA/tA are sums on accepted attempts, not sums over accepted states alone.
    All failed-attempt q/t resources contribute to the unconditional totals.
    """
    q = np.asarray(qr)
    t = np.asarray(rounds)
    a = np.asarray(accepted)
    if q.ndim != 1 or q.size == 0 or t.shape != q.shape or a.shape != q.shape:
        raise ValueError("Ledger arrays must be nonempty one-dimensional arrays of equal length")
    if q.dtype.kind not in "iu" or t.dtype.kind not in "iu":
        raise TypeError("Resource ledger arrays must contain exact integers")
    if a.dtype.kind != "b":
        if a.dtype.kind not in "iu" or np.any((a != 0) & (a != 1)):
            raise TypeError("Acceptance must be Boolean or integer 0/1")
        a = a.astype(bool)
    e = np.zeros(q.shape, dtype=bool) if errors is None else np.asarray(errors)
    if e.shape != q.shape or e.dtype.kind != "b" or np.any(e & ~a):
        raise ValueError("Logical-error indicators must be Boolean and a subset of acceptance")
    result = empty_stats(q_min=q_min, q_max=q_max, t_min=t_min, t_max=t_max)
    if not (np.all(q >= q_min) and np.all(q <= q_max)
            and np.all(t >= t_min) and np.all(t <= t_max)):
        raise ValueError("Resource observation outside the frozen circuit bounds")
    result.update(n=int(q.size), k=int(a.sum()), errors=int(e.sum()),
                  sum_q=_integer_sum(q), sum_t=_integer_sum(t),
                  sum_q2=_integer_sum(q, square=True), sum_t2=_integer_sum(t, square=True),
                  sum_qA=_integer_sum(q[a]), sum_tA=_integer_sum(t[a]))
    validate_stats(result)
    return result


def validate_stats(stats: Mapping) -> None:
    for key in (*COUNTS, *BOUNDS):
        if isinstance(stats[key], bool) or not isinstance(stats[key], (int, np.integer)):
            raise TypeError(("Sufficient statistics must be exact integers", key))
    n, k = int(stats["n"]), int(stats["k"])
    if not (0 <= int(stats["errors"]) <= k <= n):
        raise ValueError("Invalid count ordering")
    for letter in ("q", "t"):
        lower, upper = (int(stats[f"{letter}_{suffix}"]) for suffix in ("min", "max"))
        total, squares, cross = (int(stats[f"sum_{letter}{suffix}"]) for suffix in ("", "2", "A"))
        if not (0 < lower <= upper and lower*n <= total <= upper*n
                and lower*lower*n <= squares <= upper*upper*n
                and lower*k <= cross <= upper*k and 0 <= cross <= total):
            raise ValueError(("Inconsistent resource sufficient statistics", letter))
        if total*total > n*squares:
            raise ValueError(("Negative empirical resource variance", letter))
        if k and k*squares - 2*total*cross + total*total < 0:
            raise ValueError(("Negative ratio-estimator residual variance", letter))


def merge_stats(blocks: Iterable[Mapping]) -> dict:
    """Merge exact counters only; duplicate block ownership is the caller's job."""
    iterator = iter(blocks)
    try:
        first = next(iterator)
    except StopIteration:
        raise ValueError("At least one aggregate is needed") from None
    validate_stats(first)
    result = {key: int(first[key]) for key in (*COUNTS, *BOUNDS)}
    for block in iterator:
        validate_stats(block)
        if any(int(block[key]) != result[key] for key in BOUNDS):
            raise ValueError("Cannot merge different predeclared circuit bounds")
        for key in COUNTS:
            result[key] += int(block[key])
    validate_stats(result)
    return result


def mean_bounds(row: Mapping, metric: str, delta: float = .05/4) -> tuple[float, float]:
    """The unchanged mean-resource / accept-probability confidence construction."""
    if metric not in ("qr", "rounds"):
        raise ValueError(metric)
    n, k = int(row["attempts"]), int(row["accepted"])
    accept_low, accept_high = interval(n, k, delta)
    lower, upper = float(row[metric+"_min_bound"]), float(row[metric+"_max_bound"])
    mean = float(row[metric+"_mean_per_attempt"])
    if not (0 < lower <= mean <= upper and math.isfinite(upper)):
        raise ValueError("Invalid fixed range or per-attempt mean")
    eps = (upper-lower) * math.sqrt(math.log(2/delta)/(2*n))
    return (max(lower, mean-eps)/accept_high,
            min(upper, mean+eps)/accept_low if accept_low else math.inf)


def finalize_record(stats: Mapping, metadata: Mapping | None = None, **extra_metadata) -> dict:
    """Turn fixed-N merged counters into the prior release's record schema."""
    validate_stats(stats)
    n, k = int(stats["n"]), int(stats["k"])
    if n == 0:
        raise ValueError("Cannot finalize an empty run")
    row = dict(metadata or {})
    row.update(extra_metadata)
    row.update(attempts=n, accepted=k, errors=int(stats["errors"]), sparse=k < 100,
               estimate_defined=k > 0, accept=k/n,
               error_given_accept=int(stats["errors"])/k if k else None)
    row["accept_low95"], row["accept_high95"] = interval(n, k)
    row["error_low95"], row["error_high95"] = interval(k, int(stats["errors"])) if k else (None, None)
    for metric, letter in (("qr", "q"), ("rounds", "t")):
        total, squares, cross = (int(stats[f"sum_{letter}{suffix}"]) for suffix in ("", "2", "A"))
        row[metric] = total/k if k else None
        row[metric+"_total"] = total
        row[metric+"_mean_per_attempt"] = total/n
        row[metric+"_min_bound"] = int(stats[letter+"_min"])
        row[metric+"_max_bound"] = int(stats[letter+"_max"])
        # sum_i (x_i - (sum x / k) A_i)^2 has exactly zero residual mean.
        # Its numerator is accumulated with Python integers before conversion.
        numerator = k*squares - 2*total*cross + total*total if k else 0
        row[metric+"_delta_se"] = math.sqrt((numerator*n)/(k**3*(n-1))) if k and n > 1 else None
        low, high = mean_bounds(row, metric, delta=.05/2)
        row[metric+"_low95"] = low
        row[metric+"_high95"] = high if math.isfinite(high) else None
        row[metric+"_upper_unbounded"] = not math.isfinite(high)
    row["interval_method"] = INTERVAL_METHOD
    return row


def comparison(g: Mapping, m: Mapping) -> dict:
    """Compare independent arms; retain undefined points and unbounded limits."""
    for name in ("d", "D", "p"):
        if g[name] != m[name]:
            raise ValueError(("Unmatched comparison", name))
    if g["method"] != "Gidney" or m["method"] != "Multiplexing":
        raise ValueError("Expected Gidney then Multiplexing")
    defined = int(g["accepted"]) > 0 and int(m["accepted"]) > 0
    result = dict(d=g["d"], D=g["D"], p=g["p"], N=m["N"],
                  gidney_attempts=g["attempts"], mux_attempts=m["attempts"],
                  gidney_accepted=g["accepted"], mux_accepted=m["accepted"],
                  sparse=min(g["accepted"], m["accepted"]) < 100,
                  estimate_defined=defined, interval_method=COMPARISON_METHOD)
    for name, metric, num, den, prefix in (("cost_ratio", "qr", m, g, "cost"),
                                          ("speedup", "rounds", g, m, "speed")):
        num_low, num_high = mean_bounds(num, metric)
        den_low, den_high = mean_bounds(den, metric)
        low, high = num_low/den_high, num_high/den_low
        result[name] = num[metric]/den[metric] if defined else None
        result[prefix+"_low95"] = low
        result[prefix+"_high95"] = high if math.isfinite(high) else None
        result[prefix+"_upper_unbounded"] = not math.isfinite(high)
        result["gidney_"+metric], result["mux_"+metric] = g[metric], m[metric]
    # Same numerator direction as the single-axis relative plot.
    result["rounds_ratio"] = m["rounds"]/g["rounds"] if defined else None
    result["rounds_low95"] = 1/result["speed_high95"] if result["speed_high95"] is not None else 0.
    result["rounds_high95"] = 1/result["speed_low95"] if result["speed_low95"] > 0 else None
    result["rounds_upper_unbounded"] = result["rounds_high95"] is None
    return result
