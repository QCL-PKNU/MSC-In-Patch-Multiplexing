"""R10 IC-conditioned resource accounting (intermediate evidence, never an error-free output cost).

Inputs: the reviewed internal IC statistics (``ic_internal_stats/aggregate.json``: 16 pass-mask categories per
cell, IC-only per-attempt cost) and, for certified configurations only, the outer per-winner / per-phase
success costs C_success(c, r).  Winner probability given the pass mask m: P(c | m) = 1/|m| (iid U(0,1) argmax
rule of ``SharedQubitCultivationSampler._select_winners``, digest-checked).  With p = P(m != 0) and
pi_c = sum_m P(m) [c in m] / |m| / p:

    E = sum_k (1-p)^k p [k C_fail + sum_c pi_c C_success(c, r_k)],   r_k = phase of retry k (period P)
      = C_fail (1-p)/p + sum_{j<P} S(j) p (1-p)^j / (1 - (1-p)^P),   S(j) = sum_c pi_c C_success(c, j).

Intervals: multinomial delta method over the 16 categories (approximate, not simultaneous).  Label:
``IC-conditioned``; baseline completion boundaries are kept separate.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any, Callable, Sequence

import numpy as np

from cultiv._outer import CODE_ROOT

LABEL = 'IC-conditioned accounting (winner-specific paths, failed retries, N_T waiting); not an error-free output cost'
AGGREGATE = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal_stats' / 'aggregate.json'


def mask_bits(m: int) -> list[int]:
    return [c for c in range(4) if (m >> c) & 1]


def winner_probabilities(probs16: Sequence[float]) -> tuple[float, list[float]]:
    p = 1.0 - probs16[0]
    pi = [0.0] * 4
    for m in range(1, 16):
        cs = mask_bits(m)
        for c in cs:
            pi[c] += probs16[m] / len(cs)
    return p, [x / p for x in pi] if p > 0 else pi


def expected_cost(probs16: Sequence[float], c_fail: float, c_success: Callable[[int, int], float], period: int) -> float:
    p, pi = winner_probabilities(probs16)
    if p <= 0:
        return float('inf')
    S = [sum(pi[c] * c_success(c, j) for c in range(4)) for j in range(period)]
    q = 1.0 - p
    return c_fail * q / p + sum(S[j] * p * q ** j for j in range(period)) / (1.0 - q ** period)


def expected_cost_series(probs16, c_fail, c_success, period, k_max: int = 20000) -> float:
    p, pi = winner_probabilities(probs16)
    q = 1.0 - p
    return sum(q ** k * p * (k * c_fail + sum(pi[c] * c_success(c, k % period) for c in range(4))) for k in range(k_max))


def gradient(probs16, c_fail, c_success, period) -> np.ndarray:
    """Analytic gradient of E with respect to the 16 category probabilities (free parametrisation; the
    multinomial covariance carries the simplex constraint)."""
    probs16 = np.asarray(probs16, dtype=float)
    p = 1.0 - probs16[0]
    q = 1.0 - p
    raw = np.zeros(4)
    for m in range(1, 16):
        for c in mask_bits(m):
            raw[c] += probs16[m] / len(mask_bits(m))
    Sj = lambda j: sum(raw[c] * c_success(c, j) for c in range(4))          # p * S(j)
    D = 1.0 - q ** period
    T = sum(Sj(j) * q ** j for j in range(period)) / D                      # sum_j p S(j) q^j / D
    dT_dq = (sum(Sj(j) * j * q ** (j - 1) for j in range(1, period)) * D + sum(Sj(j) * q ** j for j in range(period))
             * period * q ** (period - 1)) / D ** 2
    g = np.zeros(16)
    # E = c_fail q / (1 - q) + T(raw, q), q = probs16[0]
    g[0] = c_fail / (1.0 - q) ** 2 + dT_dq
    for m in range(1, 16):
        cs = mask_bits(m)
        g[m] = sum(sum(c_success(c, j) / len(cs) for c in cs) * q ** j for j in range(period)) / D
    return g


def delta_interval(counts16: Sequence[int], c_fail, c_success, period, z: float = 2.5758) -> dict[str, Any]:
    n = float(sum(counts16))
    pr = np.asarray(counts16, dtype=float) / n
    g = gradient(pr, c_fail, c_success, period)
    cov = (np.diag(pr) - np.outer(pr, pr)) / n
    se = float(np.sqrt(max(g @ cov @ g, 0.0)))
    e = expected_cost(pr, c_fail, c_success, period)
    return {'E': e, 'se': se, 'interval': [e - z * se, e + z * se], 'label': 'delta method, approximate, not simultaneous'}


def numeric_gradient(probs16, c_fail, c_success, period, h: float = 1e-7) -> np.ndarray:
    base = np.asarray(probs16, dtype=float)
    g = np.zeros(16)
    for m in range(16):
        up, dn = base.copy(), base.copy()
        up[m] += h
        dn[m] -= h
        g[m] = (expected_cost(up, c_fail, c_success, period) - expected_cost(dn, c_fail, c_success, period)) / (2 * h)
    return g


def winner_rule_digest() -> str:
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    return hashlib.sha256(inspect.getsource(SharedQubitCultivationSampler._select_winners).encode()).hexdigest()


def winner_in_mask_check(trials: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Runs the production winner rule on random masks: the winner is always in m; frequencies ~ 1/|m|."""
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    rng = np.random.default_rng(seed)
    obj = SharedQubitCultivationSampler.__new__(SharedQubitCultivationSampler)
    obj._winner_rng = np.random.default_rng(seed + 1)
    masks = rng.integers(1, 16, size=trials)
    cp = np.array([[(m >> c) & 1 for m in masks] for c in range(4)], dtype=bool)
    winners, any_pass = obj._select_winners(cp)
    inside = all(cp[w, i] for i, w in enumerate(winners))
    return {'winner_in_mask': bool(inside and any_pass.all()), 'trials': trials}


def aggregate_marginal_problems(path=AGGREGATE) -> dict[str, Any]:
    agg = json.loads(path.read_text())
    probs, rows = [], []
    for cell in agg['cells']:
        pat = cell.get('patterns')
        if pat is None:
            continue
        n = sum(pat)
        x = n - pat[0]
        ap = cell.get('any_pass', {})
        if ap.get('n') != n or ap.get('x') != x:
            probs.append(f'aggregate cell {cell.get("label", "?")}: any_pass (x, n) = ({ap.get("x")}, {ap.get("n")}) != patterns ({x}, {n})')
        rows.append({'n': n, 'x': x, 'C_per_attempt': cell.get('cost', {}).get('C_per_attempt')})
    return {'rows': rows, 'problems': probs}


def fixtures() -> dict[str, Any]:
    probs16 = np.array([0.02] + [0.98 / 15] * 15)
    cs = lambda c, j: 100.0 + 10 * c + 3 * j
    e = expected_cost(probs16, 50.0, cs, 6)
    s = expected_cost_series(probs16, 50.0, cs, 6)
    g = gradient(probs16, 50.0, cs, 6)
    gn = numeric_gradient(probs16, 50.0, cs, 6)
    # toy check of pi: single-IC masks only
    t = [0.5, 0.5] + [0.0] * 14
    p, pi = winner_probabilities(t)
    return {'closed_equals_series': abs(e - s) < 1e-6 * max(1.0, abs(e)), 'gradient_matches_numeric': bool(np.allclose(g, gn, rtol=1e-4, atol=1e-4)),
            'toy_pi': abs(p - 0.5) < 1e-12 and abs(pi[0] - 1.0) < 1e-12, 'E': e, 'series': s}
