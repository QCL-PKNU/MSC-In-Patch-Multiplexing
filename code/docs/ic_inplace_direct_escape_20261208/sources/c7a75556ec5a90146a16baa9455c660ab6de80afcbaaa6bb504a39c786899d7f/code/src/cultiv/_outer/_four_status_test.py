"""plan-16 R0 allow list and R12 status (part of ``outer_baseline_preservation_mismatch_count`` /
``outer_status_derivation_mismatch_count``).

* The existing non-test ``cultiv/_outer`` modules whose bytes differ from the final top-only snapshot (the one that
  produced the top-only status record; ``top_only_source_pin.json``) are exactly the five allowed modules; every
  other differing file is a new file, and no new file name contains ``surface_finish``.
* ``_forks_v2``: every registered original digest equals the current original bytes, and the plan-16 entries are
  exactly the three declared ones.
* The derived status has one line per four-sided stage, is never complete while C_full is unresolved, and no
  line built from a historical record.
"""

import hashlib
import json
from pathlib import Path

from cultiv._outer import _artifacts
from cultiv._outer import _forks_v2
from cultiv._outer import _metrics

SRC = Path(__file__).resolve().parents[2]
PIN = Path(__file__).resolve().parents[3] / '.outer_locks' / 'v2' / 'top_only_source_pin.json'
ALLOWED_CHANGED = frozenset({'cultiv/_outer/_freeze.py', 'cultiv/_outer/_provenance.py', 'cultiv/_outer/_store.py',
                             'cultiv/_outer/_artifacts.py', 'cultiv/_outer/_forks_v2.py'})
PLAN16_FORKS = ('merged_code_oriented', 'four_production_symbolic_refs', 'timemap_multi')


def _final_top_only() -> dict[str, str] | None:
    if not PIN.exists():
        return None
    pin = json.loads(PIN.read_text())
    finals = [r for r in pin['snapshots'].values() if 'status' in r.get('kinds', {})]
    return finals[0]['outer_files'] if len(finals) == 1 else None


def test_r0_allow_list():
    probs, rep = [], {}
    base = _final_top_only()
    if base is None:
        probs.append('top-only source pin missing or without a unique final snapshot (run _four_run_test.py::test_top_only_pin)')
        base = {}
    now = {f'cultiv/_outer/{p.name}': hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted((SRC / 'cultiv' / '_outer').glob('*.py'))
           if not (p.name.endswith('_test.py') and p.name != '_run_test.py')}
    changed = sorted(f for f in now if f in base and now[f] != base[f])
    new = sorted(f for f in now if f not in base)
    removed = sorted(f for f in base if f not in now)
    rep.update(changed=changed, new=new, removed=removed)
    if base and set(changed) != set(ALLOWED_CHANGED):
        probs.append(f'changed existing modules {changed} != allowed {sorted(ALLOWED_CHANGED)}')
    probs += [f'{f}: existing module removed' for f in removed]
    probs += [f'{f}: forbidden file name' for f in new if 'surface_finish' in f]
    for name, f in _forks_v2.FORKS.items():
        p = SRC / f['original_file']
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != f['original_sha256']:
            probs.append(f'fork {name}: original {f["original_file"]} digest differs from the registered one')
    if tuple(_forks_v2.PLAN16_ENTRIES) != PLAN16_FORKS or any(k not in _forks_v2.FORKS for k in PLAN16_FORKS):
        probs.append(f'plan-16 fork entries {_forks_v2.PLAN16_ENTRIES} != {PLAN16_FORKS}')
    _metrics.record('outer_baseline_preservation_mismatch_count', 'plan16_allow_list', probs, rep)


def test_four_status_lines():
    derived = _artifacts.status()
    probs = []
    lines = [line for line, *_ in _artifacts.FOUR_STAGES]
    if sorted(derived['stage_status']) != sorted(lines):
        probs.append('status lines differ from the four-sided stage list')
    if derived['full_goal_complete'] and 'unresolved' in derived['C_full']:
        probs.append('full_goal_complete while C_full is unresolved')
    probs += _artifacts.status_problems(json.loads(json.dumps(derived)), derived)
    _metrics.record('outer_status_derivation_mismatch_count', 'four_status_lines', probs,
                    {'lines': {k: v['status'] for k, v in derived['stage_status'].items()}, 'blockers': derived['blockers']})
