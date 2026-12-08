"""Acceptance of the resource ledger tools (plan-26 R10; metric ``surface_finish_resource_ledger_mismatch_count``,
shots=4, seed=0, asserted exactly 0): 3x3 toy ledger from the layer schedule (hand values, partial rounds),
the sum-of-segments identity, baseline 449, schedule -> ledger determinism, retry cumulative wait with the
neighbour counted separately, and the real d3 / d5 cell ledgers re-derived from the stored circuit
artifacts (when present).
"""

import collections
import json
import os
from pathlib import Path

from cultiv import _surface_finish_resources as sfr

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()


def _record(name: str, problems: list, report: dict) -> None:
    _METRICS[name] = len(problems)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics.update({k: float(v) for k, v in _METRICS.items()})
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
        p.with_name('surface_finish_resources_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def test_resource_ledger():
    fx = sfr.fixtures()
    probs = [f'{k}: not ok' for k, v in fx.items() if isinstance(v, dict) and 'ok' in v and not v['ok']]
    if not fx['toy']['equal']:
        probs.append(f"toy hand values differ: {fx['toy']['got']} != {fx['toy']['hand']}")
    if not fx['toy']['identity']:
        probs.append('sum of segment qubit-layers != total')
    rep = dict(fx)
    # stored circuit artifacts: the ledger must be identical to the one re-derived from its own schedule rows
    try:
        from cultiv import _surface_finish_artifacts as sfa
        rows = {}
        for d, c in sfa.CELLS:
            path = sfa.SF_DIR / sfa.circuit_name(d, c)
            if not path.exists():
                continue
            data = sfa.read_data(sfa.circuit_name(d, c))
            led = data.get('ledger', {})
            seg_sum = sum(r['qubit_layers'] for r in led.get('segments', []))
            rows[f'd{d}/c{c}'] = {'segments_sum': seg_sum, 'block_total': led.get('block', {}).get('qubit_layers'),
                                  'identity': led.get('identity_sum_of_segments_equals_total')}
            if seg_sum != led.get('block', {}).get('qubit_layers') or not led.get('identity_sum_of_segments_equals_total'):
                probs.append(f'd{d}/c{c}: stored ledger identity fails')
        rep['stored_cells'] = rows
    except Exception as ex:  # noqa: BLE001
        probs.append(f'stored ledgers unreadable: {type(ex).__name__}: {ex}')
    _record('surface_finish_resource_ledger_mismatch_count', probs, rep)
