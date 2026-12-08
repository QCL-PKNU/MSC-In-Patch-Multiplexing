"""R8 acceptance: ``outer_injection_p3_tool_mismatch_count``.

Tool part: table derivation fixtures (positive passes; unresolved Y, missing re-injection, P3 labelled P2,
P3 -> P2 counterexample, N0 used as a verdict, unexpected response, empty tables are rejected) and the draft's
P3 / P3->P2 / Y fixtures.  Evidence part: every cell needs a stored all8 Y / ZZ injection table with P3 bounds;
a missing table is counted.
"""

from cultiv._outer import CELLS
from cultiv._outer import _injection
from cultiv._outer import _metrics
from cultiv._outer import _store


def zz_problems(table: dict) -> list[str]:
    """R8 requires both the Y and the ZZ injection tables on every cell: a cell without ZZ rows (IF-3 not built)
    has missing evidence, whatever its Y rows show."""
    probs = [f'{h} injection rows missing' for h in ('Y', 'ZZ') if not any(k.startswith(f'{h}:') for k in table.get('injection_rows', {}))]
    note = (table.get('harnesses') or {}).get('ZZ')
    return [f'{x} ({note})' if isinstance(note, str) else x for x in probs]


def test_injection():
    fx = _injection.fixtures()
    probs = [f'injection fixture {k} not handled' for k in fx['misses']]
    st = _store.current()
    tables = {}
    for key, p in _store.payloads(st, 'injection'):
        if 'draft_fixtures' in p:
            probs += [f'draft fixture {k} failed' for k, v in p['draft_fixtures'].items() if not v.get('ok')]
        if 'table' in p:
            tables[(key.get('d'), key.get('c'))] = p['table']
            probs += [f"d{key.get('d')} c{key.get('c')}: {x}" for x in _injection.table_problems(p['table'])]
            probs += [f"d{key.get('d')} c{key.get('c')}: {x}" for x in zz_problems(p['table'])]
    probs += [f'd{d} c{c}: actual injection table / P3 bounds missing' for d, c in CELLS if (d, c) not in tables]
    _metrics.record('outer_injection_p3_tool_mismatch_count', 'injection', probs, {'fixtures': fx, 'n_tables': len(tables)})
