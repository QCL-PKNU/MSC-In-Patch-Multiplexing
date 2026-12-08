"""R10 IC-conditioned resource accounting (user answer 2026-11-09: cumulative R / RX activation, as the internal IC).

Rule (``_lifetime_cost.activated_sets``): a qubit counts from its first R / RX on and is never released;
K(stream) = sum over TICK layers of |A_t|.  Computed on the actual stream U_d(c, k) (k failed attempts, then the
successful attempt and the outer path to B_out), with and without the fixed neighbour N_T.

Decomposition (checked against the direct value for every k = 0..6):

    K(c, k) = C_1 + k * C_sat + T(c, k mod P)

* C_1   first attempt (layers [0, A)); its IC-only restriction must equal the internal C_per_attempt;
* C_sat every further attempt: everything activated stays active (A layers x the saturated set);
* T(c, r) layers after the successful attempt's B_open to B_out (winner c, N_T phase residue r, period P).

Expected value over retries with pass-mask categories m (16) and winner probability 1/|m| (q = P(m = 0)):

    E = C_1 + C_sat q / (1 - q) + sum_{j<P} q^j / (1 - q^P) * sum_c raw_c T(c, j),   raw_c = sum_{m ∋ c} P(m) / |m|

with the series check, the analytic delta-method gradient (checked against a numeric one) and an approximate,
non-simultaneous interval.  Labels: every ledger value is ``uncertified_configuration`` unless the configuration
is certified (R12 adoption conditions); comparison rows (differences, ratios, ranks, baseline deltas) are built
only by ``comparison_rows`` and only for certified configurations.  The internal C / p appears as a reference
column only.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

LABEL = 'IC-conditioned accounting (cumulative R/RX activation); not an error-free output cost'
UNCERTIFIED = 'uncertified_configuration'
COMPARISON_FIELDS = ('difference', 'ratio', 'rank', 'vs_baseline', 'delta_to', 'relative')
RESET_NAMES = ('R', 'RX')


class ComparisonRefused(RuntimeError):
    pass


# ── activation (library rule and an independent scanner) ─────────────────

def activation_counts(layers: Sequence[Sequence[Any]], include: set[int] | None = None) -> list[int]:
    """Library rule (``_lifetime_cost.activated_sets``), optionally restricted to ``include``."""
    from cultiv._lifetime_cost import activated_sets
    cum, _ = activated_sets([list(L) for L in layers])
    return [len(a if include is None else (a & include)) for a in cum]


def independent_activation(layers: Sequence[Sequence[Any]], include: set[int] | None = None) -> list[int]:
    """Independent scanner: walks every target of every R / RX in order; no shared code with the library."""
    seen: set[int] = set()
    out = []
    for L in layers:
        for inst in L:
            if inst.name in RESET_NAMES:
                for t in inst.targets_copy():
                    if include is None or t.value in include:
                        seen.add(t.value)
        out.append(len(seen))
    return out


def first_last_touch(layers: Sequence[Sequence[Any]]) -> list[int]:
    """The REJECTED rule (first to last touch); kept only to show that the ledger detects it."""
    first, last = {}, {}
    for i, L in enumerate(layers):
        for inst in L:
            for t in inst.targets_copy():
                if t.is_combiner or t.is_measurement_record_target:
                    continue
                first.setdefault(t.value, i)
                last[t.value] = i
    prof = [0] * len(layers)
    for q, f in first.items():
        for i in range(f, last[q] + 1):
            prof[i] += 1
    return prof


# ── decomposition / closed form ───────────────────────────────────────────

def stream_cost(layers, b_open: int, attempt_layers: int, include: set[int] | None = None) -> dict[str, Any]:
    lib = activation_counts(layers, include)
    ind = independent_activation(layers, include)
    k = b_open // attempt_layers - 1
    A = attempt_layers
    c1 = sum(lib[:A])
    csat = [sum(lib[(j + 1) * A:(j + 2) * A]) for j in range(k)]
    return {'K': sum(lib), 'per_layer_equal_independent': lib == ind, 'C_1': c1, 'C_sat_attempts': csat,
            'T': sum(lib[b_open:]), 'k': k, 'n_layers': len(layers), 'b_open': b_open}


def decomposition(costs: dict[int, dict[str, Any]], period: int) -> dict[str, Any]:
    """costs: k -> stream_cost of one winner.  C_1 equal over k, every saturated attempt equal, T periodic in k."""
    c1 = {k: v['C_1'] for k, v in costs.items()}
    sat = sorted({x for v in costs.values() for x in v['C_sat_attempts']})
    T = {k: v['T'] for k, v in costs.items()}
    probs = []
    if len(set(c1.values())) != 1:
        probs.append(f'C_1 depends on k: {c1}')
    if len(sat) > 1:
        probs.append(f'saturated attempt cost not constant: {sat}')
    for k in T:
        if k + period in T and T[k] != T[k + period]:
            probs.append(f'T not periodic: T({k}) != T({k + period})')
    C1 = next(iter(c1.values()))
    Csat = sat[0] if sat else None
    for k, v in costs.items():
        want = C1 + k * (Csat or 0) + T[k % period if (k % period) in T else k]
        if v['K'] != want:
            probs.append(f'K(k={k}) = {v["K"]} != C_1 + k C_sat + T = {want}')
    return {'C_1': C1, 'C_sat': Csat, 'T': {j: T[j] for j in range(period) if j in T}, 'problems': probs}


def raw_weights(probs16: Sequence[float]) -> np.ndarray:
    raw = np.zeros(4)
    for m in range(1, 16):
        cs = [c for c in range(4) if (m >> c) & 1]
        for c in cs:
            raw[c] += probs16[m] / len(cs)
    return raw


def expected(probs16, C1: float, Csat: float, T: Callable[[int, int], float], period: int) -> float:
    q = float(probs16[0])
    raw = raw_weights(probs16)
    D = 1.0 - q ** period
    return C1 + Csat * q / (1.0 - q) + sum(q ** j / D * sum(raw[c] * T(c, j) for c in range(4)) for j in range(period))


def expected_series(probs16, C1, Csat, T, period, k_max: int = 4000) -> float:
    q = float(probs16[0])
    p = 1.0 - q
    pi = raw_weights(probs16) / p
    return sum(q ** k * p * (C1 + k * Csat + sum(pi[c] * T(c, k % period) for c in range(4))) for k in range(k_max))


def expected_direct(probs16, K: Callable[[int, int], float], k_max: int = 4000) -> float:
    """Directly from the per-stream totals K(c, k) (k beyond the computed streams via the periodic extension
    supplied by the caller)."""
    q = float(probs16[0])
    p = 1.0 - q
    pi = raw_weights(probs16) / p
    return sum(q ** k * p * sum(pi[c] * K(c, k) for c in range(4)) for k in range(k_max))


def gradient(probs16, C1, Csat, T, period) -> np.ndarray:
    q = float(probs16[0])
    raw = raw_weights(probs16)
    D = 1.0 - q ** period
    S = [sum(raw[c] * T(c, j) for c in range(4)) for j in range(period)]
    g = np.zeros(16)
    g[0] = Csat / (1.0 - q) ** 2 + sum(S[j] * ((j * q ** (j - 1) if j else 0.0) * D + q ** j * period * q ** (period - 1)) / D ** 2
                                        for j in range(period))
    for m in range(1, 16):
        cs = [c for c in range(4) if (m >> c) & 1]
        g[m] = sum(q ** j / D * sum(T(c, j) for c in cs) / len(cs) for j in range(period))
    return g


def numeric_gradient(probs16, C1, Csat, T, period, h: float = 1e-7) -> np.ndarray:
    base = np.asarray(probs16, dtype=float)
    g = np.zeros(16)
    for m in range(16):
        up, dn = base.copy(), base.copy()
        up[m] += h
        dn[m] -= h
        g[m] = (expected(up, C1, Csat, T, period) - expected(dn, C1, Csat, T, period)) / (2 * h)
    return g


def delta_interval(counts16: Sequence[int], C1, Csat, T, period, z: float = 2.5758) -> dict[str, Any]:
    n = float(sum(counts16))
    pr = np.asarray(counts16, dtype=float) / n
    g = gradient(pr, C1, Csat, T, period)
    cov = (np.diag(pr) - np.outer(pr, pr)) / n
    se = float(np.sqrt(max(g @ cov @ g, 0.0)))
    e = expected(pr, C1, Csat, T, period)
    return {'E': e, 'se': se, 'interval': [e - z * se, e + z * se], 'label': 'delta method, approximate, not simultaneous'}


# ── ledger / comparison separation ────────────────────────────────────────

# schema of a ledger row's configuration values (top level); nested values may hold only these keys as well
ALLOWED_VALUE_KEYS = frozenset({
    'E', 'se', 'interval', 'label', 'K', 'C_1', 'C_sat', 'T', 'period', 'noise', 'n', 'patterns', 'p_any_pass', 'pi_winner',
    'with_N', 'without_N', 'area_with_N', 'area_without_N', 'attempt_layers', 'streams', 'decomposition', 'problems',
    'internal_C_per_attempt', 'internal_C_over_p_reference', 'E_series', 'E_direct', 'k', 'n_layers', 'b_open',
    'C_sat_attempts', 'per_layer_equal_independent', 'winner', 'phase', 'chain_ref', 'completion_boundary'})


def comparison_paths(x: Any, path: str = '') -> list[str]:
    """Every key (at any depth, inside objects and arrays) that names a comparison-type quantity."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            p = f'{path}.{k}' if path else str(k)
            if any(f in str(k).lower() for f in COMPARISON_FIELDS):
                out.append(p)
            out += comparison_paths(v, p)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            out += comparison_paths(v, f'{path}[{i}]')
    return out


def schema_violations(values: dict[str, Any]) -> list[str]:
    out = [f'unknown value key {k!r}' for k in values if k not in ALLOWED_VALUE_KEYS and not str(k).isdigit()]
    return out + [f'comparison-type field {p}' for p in comparison_paths(values)]


def ledger_row(config: str, values: dict[str, Any], certified: bool) -> dict[str, Any]:
    bad = schema_violations(values)
    if bad:
        raise ComparisonRefused(f'ledger row outside the schema: {bad[:4]}')
    return {'configuration': config, 'certified': bool(certified), 'label': LABEL if certified else f'{LABEL}; {UNCERTIFIED}',
            'values': values}


def comparison_rows(configs: Sequence[dict[str, Any]], baseline: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Differences / ratios / ranks between configurations: only for certified configurations."""
    unc = [c['configuration'] for c in configs if not c.get('certified')]
    if unc or (baseline is not None and not baseline.get('certified', True)):
        raise ComparisonRefused(f'comparison refused: uncertified configurations {unc}')
    ranked = sorted(configs, key=lambda c: c['values']['E'])
    best = ranked[0]['values']['E']
    return [{'configuration': c['configuration'], 'rank': i + 1, 'difference': c['values']['E'] - best,
             'ratio': c['values']['E'] / best if best else None} for i, c in enumerate(ranked)]


def ledger_problems(led: dict[str, Any]) -> list[str]:
    probs = []
    certified = {r['configuration'] for r in led.get('rows', []) if r.get('certified')}
    for r in led.get('rows', []):
        if not r.get('certified') and UNCERTIFIED not in r.get('label', ''):
            probs.append(f'{r.get("configuration")}: uncertified row without the label')
        if LABEL not in r.get('label', ''):
            probs.append(f'{r.get("configuration")}: IC-conditioned label missing')
        bad = schema_violations(r.get('values', {}))
        if bad:
            probs.append(f'{r.get("configuration")}: ledger row outside the schema {bad[:4]}')
    for row in led.get('comparison_rows', []):
        if row.get('configuration') not in certified:
            probs.append(f'comparison row for an uncertified configuration {row.get("configuration")}')
    return probs


# ── fixtures ──────────────────────────────────────────────────────────────

def _toy_layers():
    import stim
    c = stim.Circuit('R 0 1\nTICK\nH 0\nTICK\nRX 2\nCX 0 2\nTICK\nM 1 2\nTICK\nH 0\nTICK\nR 1\nTICK\nM 0 1')
    layers, cur = [], []
    for inst in c:
        if inst.name == 'TICK':
            layers.append(cur)
            cur = []
        else:
            cur.append(inst)
    layers.append(cur)
    return layers


def fixtures() -> dict[str, Any]:
    out: dict[str, Any] = {}
    L = _toy_layers()
    hand = [2, 2, 3, 3, 3, 3, 3]                       # qubits 0,1 from layer 0; 2 from layer 2; 1 re-reset (not new)
    out['hand_library'] = activation_counts(L) == hand
    out['hand_independent'] = independent_activation(L) == hand
    out['first_last_touch_detected'] = first_last_touch(L) == [2, 2, 3, 3, 2, 2, 2] != hand   # qubit 2 released after its last touch
    probs16 = np.array([0.1] + [0.9 / 15] * 15)
    T = lambda c, j: 1000.0 + 10 * c + 7 * j
    e, s = expected(probs16, 50.0, 30.0, T, 6), expected_series(probs16, 50.0, 30.0, T, 6)
    K = lambda c, k: 50.0 + k * 30.0 + T(c, k % 6)
    out['closed_equals_series'] = abs(e - s) < 1e-6 * e
    out['closed_equals_direct'] = abs(e - expected_direct(probs16, K)) < 1e-6 * e
    out['gradient_matches_numeric'] = bool(np.allclose(gradient(probs16, 50.0, 30.0, T, 6), numeric_gradient(probs16, 50.0, 30.0, T, 6),
                                                       rtol=1e-4, atol=1e-3))
    cert = ledger_row('A', {'E': 10.0}, True)
    unc = ledger_row('B', {'E': 9.0}, False)
    try:
        comparison_rows([cert, unc])
        out['uncertified_comparison_refused'] = False
    except ComparisonRefused:
        out['uncertified_comparison_refused'] = True
    try:
        ledger_row('C', {'E': 1.0, 'ratio_to_baseline': 0.5}, False)
        out['comparison_field_in_ledger_refused'] = False
    except ComparisonRefused:
        out['comparison_field_in_ledger_refused'] = True
    for name, vals in (('nested_object', {'E': 1.0, 'with_N': {'ratio_to_baseline': 0.5}}),
                       ('nested_array', {'E': 1.0, 'streams': [{'K': 3}, {'rank': 2}]}),
                       ('unknown_key', {'E': 1.0, 'savings': 3.0})):
        try:
            ledger_row('N', vals, False)
            out[f'{name}_comparison_refused_at_build'] = False
        except ComparisonRefused:
            out[f'{name}_comparison_refused_at_build'] = True
        forged_row = {'configuration': 'N', 'certified': False, 'label': f'{LABEL}; {UNCERTIFIED}', 'values': vals}
        out[f'{name}_comparison_rejected_by_check'] = bool(ledger_problems({'rows': [forged_row], 'comparison_rows': []}))
    forged = {'rows': [unc], 'comparison_rows': [{'configuration': 'B', 'rank': 1, 'difference': 0.0}]}
    out['injected_conditional_comparison_rejected'] = bool(ledger_problems(forged))
    out['clean_ledger_accepted'] = not ledger_problems({'rows': [cert, unc], 'comparison_rows': comparison_rows([cert])})
    return out
