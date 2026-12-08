"""Metric recording shared by the outer acceptance tests (shots = 4, seed = 0; every metric asserted 0).

Same file protocol as the internal acceptance tests: the controller passes ``COLLAB_METRICS_FILE``; each
metric is the sum of its parts recorded in this process, merged into the existing file (other test modules
of the same check write their own metrics into it).  A per-part report is written next to the file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

METRIC_SHOTS = 4
METRIC_SEED = 0
_PARTS: dict[tuple[str, str], int] = {}


def record(metric: str, part: str, problems: list, report: dict | None = None, *, assert_zero: bool = True) -> None:
    _PARTS[(metric, part)] = len(problems)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics[metric] = float(sum(v for (m, _), v in _PARTS.items() if m == metric))
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
        p.with_name(f'outer_{part}_report.json').write_text(
            json.dumps({'problems': problems, **(report or {})}, indent=1, default=str) + '\n')
    if assert_zero:
        assert not problems, problems[:10]
