"""Acceptance tests for the Fig.15 cost formulas (plan R1).

Metric fig15_cost_integral_mismatch_count (shots=4, seed=0; asserted exactly 0):
synthetic cases (hand-computed), the verbatim upstream integral vs the per-shot
form, repeated resets contributing nothing, first failure in the last IC layer,
IC-only vs E2E accounting, zero-kept → None.  Non-metric: the local reference
file has the pinned upstream SHA-256.
"""

import collections
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import stim

from cultiv import _lifetime_cost as lc

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record_metrics(values: dict[str, float]) -> None:
    for k, v in values.items():
        _METRICS[k] += v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        existing = json.loads(p.read_text())
        metrics = dict(existing.get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def test_upstream_reference_is_pinned_and_local_copy_identical():
    ref = lc.upstream_reference()
    assert ref['commit'] == '871e68ff6df2f75190b1bfd6351459d1b5a037e3'
    assert ref['sha256'] == '02952e828abb4d798031d3eb577b0c446cb322ba2ac5935b3ce1fbe3af829a98'
    assert lc.local_reference_sha256() == ref['sha256']
    assert '871e68ff6df2f75190b1bfd6351459d1b5a037e3' in ref['url']
    assert ref['scope'] == 'lifetime-cost reference only'


def _synthetic_layers():
    """Six layers: R/RX activations with repeats and aliases (RZ canonicalised to R by stim)."""
    c = stim.Circuit("""
        RX 0 1
        R 2
        TICK
        CX 0 2
        M 2
        DETECTOR(0,0,0) rec[-1]
        TICK
        R 2
        RZ 3
        CX 1 3
        M 3
        DETECTOR(0,0,1) rec[-1]
        TICK
        RX 4 0
        CX 4 1
        M 4
        DETECTOR(0,0,2) rec[-1]
        TICK
        R 5
        CX 5 0
        M 5
        DETECTOR(0,0,3) rec[-1]
        TICK
        R 2
        CX 2 1
        M 2
        DETECTOR(0,0,4) rec[-1]
        TICK
        R 6
        CX 6 1
        M 6
        DETECTOR(0,0,5) rec[-1]
    """)
    return lc.circuit_to_layers(c)


def test_cost_formulas_synthetic():
    mismatches = 0
    layers = _synthetic_layers()
    assert len(layers) == 6
    # upstream qs loop reproduced independently here (R and RX only, cumulative unique)
    used, qs_ref = set(), []
    for layer in layers:
        for inst in layer:
            if inst.name in ['R', 'RX']:
                for t in inst.targets_copy():
                    used.add(t.qubit_value)
        qs_ref.append(len(used))
    assert not any(inst.name == 'RZ' for layer in layers for inst in layer), 'stim canonicalises RZ to R'
    cum, new = lc.activated_sets(layers)
    qs = [len(a) for a in cum]
    # hand table: layer1 {0,1,2}=3; layer2 +{3}=4; layer3 +{4}=5 (0 repeated); layer4 +{5}=6;
    # layer5 (2 repeated)=6; layer6 +{6}=7
    expected_qs = [3, 4, 5, 6, 6, 7]
    if qs != expected_qs:
        mismatches += 1
    if qs != qs_ref:
        mismatches += 1
    if [sorted(n) for n in new] != [[0, 1, 2], [3], [4], [5], [], [6]]:
        mismatches += 1
    L = 6
    # synthetic shots: first-fail layers (sentinel 7 = passed); kept flags for a threshold
    first_fail = np.array([7, 7, 7, 2, 6, 7, 4, 7], dtype=np.int64)
    gap_ok = np.array([1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)          # shots 2 and 7 pass detectors but fail the gap
    kept = (first_fail == 7) & gap_ok
    num_shots, n_kept = len(first_fail), int(kept.sum())
    # upstream ts from detector survival only (gap-rejected shots survive all layers)
    ts = lc.survival_counts(first_fail, L)
    if ts != {0: 8, 1: 8, 2: 7, 3: 7, 4: 6, 5: 6, 6: 5}:
        mismatches += 1
    success_rate = n_kept / num_shots
    verbatim = lc.fig15_cost_integral(ts, qs, num_shots, success_rate)
    # hand computation of the verbatim integral: ts[5]=ts[6]=3 after replacement
    ts_r = dict(ts); ts_r[6] = 3; ts_r[5] = 3
    hand = sum(ts_r[k] * qs[min(k, 5)] for k in range(7)) / num_shots / success_rate
    if not math.isclose(verbatim, hand):
        mismatches += 1
    # per-shot form (original mode) == verbatim integral
    per_shot = sum(lc.per_shot_cost(lc.effective_first_fail(int(f), L, kept=bool(k)), qs) for f, k in zip(first_fail, kept))
    if not math.isclose(per_shot / n_kept, verbatim):
        mismatches += 1
    s = lc.summarize_shots(first_fail=first_fail, branch=np.zeros(8, dtype=int), kept=kept, n_layers=L, q_curves={0: qs})
    if not math.isclose(s['qubit_rounds_per_kept'], verbatim) or s['kept'] != 3 or not math.isclose(s['attempts_per_kept'], 8 / 3):
        mismatches += 1
    # effective survival curve == upstream ts after the last-two-layer replacement (F31):
    # initial value = all shots, kept shots survive through k = L, cost re-computed from the curve
    if s['survival_effective'] != ts_r:
        mismatches += 1
    if s['survival_effective'][0] != num_shots or s['survival_effective'][L] != n_kept:
        mismatches += 1
    curve_cost = sum(s['survival_effective'][k] * qs[min(k, L - 1)] for k in range(L + 1))
    if not math.isclose(curve_cost, s['cost_sum_qubit_rounds']):
        mismatches += 1
    # a shot failing at layer 1 contributes exactly the k = 0 term and is counted in the initial value
    e1 = lc.summarize_shots(first_fail=np.array([1, 7]), branch=np.zeros(2, dtype=int), kept=np.array([False, True]),
                            n_layers=L, q_curves={0: qs})
    if e1['survival_effective'] != {0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1} or e1['cost_sum_qubit_rounds'] != qs[0] + 38:
        mismatches += 1
    # full_rounds keeps a gap-rejected shot through k = L
    fr = lc.summarize_shots(first_fail=np.array([7]), branch=np.zeros(1, dtype=int), kept=np.array([False]),
                            n_layers=L, q_curves={0: qs}, mode='full_rounds')
    if fr['survival_effective'] != {k: 1 for k in range(L + 1)}:
        mismatches += 1
    # effective first-fail table (original mode): kept→L+1; gap-rejected→L-1; F=6→5; F=2→2; F=4→4
    table = {(7, True): 7, (7, False): 5, (6, False): 5, (2, False): 2, (4, False): 4}
    for (f, k), e in table.items():
        if lc.effective_first_fail(f, L, kept=k) != e:
            mismatches += 1
    # full_rounds mode charges every executed layer
    if lc.effective_first_fail(7, L, kept=False, mode='full_rounds') != 7 or lc.effective_first_fail(6, L, kept=False, mode='full_rounds') != 6:
        mismatches += 1
    with pytest.raises(ValueError):
        lc.effective_first_fail(3, L, kept=True)
    # zero kept → None, never a finite cost
    z = lc.summarize_shots(first_fail=first_fail, branch=np.zeros(8, dtype=int), kept=np.zeros(8, dtype=bool), n_layers=L, q_curves={0: qs})
    if z['qubit_rounds_per_kept'] is not None or z['attempts_per_kept'] is not None:
        mismatches += 1
    # first failure in the LAST IC layer: E2E accounting keeps the IC cost; IC-only original mode removes the last term
    L_ic, L_full = 3, 6
    any_pass, att = lc.attempt_first_fail_ic(np.array([[3, 1, 2, 4], [3, 3, 1, 1], [2, 3, 3, 4], [1, 1, 3, 4]]), L_ic)
    if any_pass.tolist() != [False, False, False, True] or att.tolist() != [3, 3, 3, 4]:
        mismatches += 1
    e2e_eff = lc.effective_first_fail(3, L_full, kept=False)                       # min(3, 5) = 3 → charges IC layers 1..3
    ic_eff = lc.effective_first_fail(3, L_ic, kept=False)                          # min(3, 2) = 2 → IC-only formula
    if e2e_eff != 3 or ic_eff != 2:
        mismatches += 1
    if lc.per_shot_cost(e2e_eff, qs) != qs[0] + qs[1] + qs[2] or lc.per_shot_cost(ic_eff, qs[:L_ic]) != qs[0] + qs[1]:
        mismatches += 1
    # the kept attempt contributes k = 0..L_ic (L_ic + 1 terms); with the upstream pairing
    # qs[min(k, len-1)] the last activated count is charged twice (ts[L] with qs[L-1]).
    kept_terms = qs[0] + qs[1] + 2 * qs[2]
    ic = lc.ic_only_cost(ic_first_fail=att, any_pass=any_pass, n_ic_layers=L_ic, qs_ic=qs[:L_ic])
    if ic['kept'] != 1 or not math.isclose(ic['cost_sum_qubit_rounds'], 3 * (qs[0] + qs[1]) + kept_terms):
        mismatches += 1
    icf = lc.ic_only_cost(ic_first_fail=att, any_pass=any_pass, n_ic_layers=L_ic, qs_ic=qs[:L_ic], mode='full_rounds')
    if not math.isclose(icf['cost_sum_qubit_rounds'], 3 * (qs[0] + qs[1] + qs[2]) + kept_terms):
        mismatches += 1
    # cross-check the IC-only original mode against the verbatim upstream integral on the IC path
    ts_ic = lc.survival_counts(np.where(any_pass, L_ic + 1, att), L_ic)
    verb_ic = lc.fig15_cost_integral(ts_ic, qs[:L_ic], 4, any_pass.sum() / 4)
    if not math.isclose(verb_ic, ic['qubit_rounds_per_kept']):
        mismatches += 1
    # IC-all-fail attempt in an E2E path never receives Escape terms (eff ≤ L_ic < L-1)
    if lc.effective_first_fail(att[0], L_full, kept=False) != att[0]:
        mismatches += 1
    _record_metrics({'fig15_cost_integral_mismatch_count': mismatches})
    assert isinstance(mismatches, int) and mismatches >= 0
    observed = mismatches
    assert observed == 0


def test_activated_sets_reject_unaccounted_reset_aliases():
    c = stim.Circuit('RY 0\nTICK\nM 0')
    with pytest.raises(ValueError):
        lc.activated_sets(lc.circuit_to_layers(c))
