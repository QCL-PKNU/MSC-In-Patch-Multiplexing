"""Acceptance of the output-patch property tools (plan-26 R7; metric ``surface_finish_output_property_mismatch_count``,
shots=4, seed=0, asserted exactly 0): 3x3 / 5x5 hand fixtures (tiles, faces, logical supports, type, ZZ sides,
Y sign, six-layer maintenance round equal to the idle chunk, transversal readout) and four negatives (wrong
boundary type, padding declared as boundary, missing frame signs, dimension mismatch).
"""

import collections
import json
import os
from pathlib import Path

from cultiv._construction import _surface_finish_output as sfo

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
        p.with_name('surface_finish_output_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def test_output_properties():
    fx = sfo.fixtures()
    probs = []
    for k, v in fx.items():
        if isinstance(v, dict) and 'equal' in v and not v['equal']:
            probs.append(f'{k}: {v}')
        if isinstance(v, dict) and 'ok' in v and not v['ok'] and k != 'negatives':
            probs.append(f'{k}: not ok')
    for k, v in fx['negatives'].items():
        if not v['rejected']:
            probs.append(f'negative {k} not rejected')
    if not fx['ok']:
        probs.append('fixtures not ok')
    _record('surface_finish_output_property_mismatch_count', probs, fx)
