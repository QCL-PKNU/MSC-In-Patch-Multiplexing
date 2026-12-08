"""Generator nodes of the outer work, stage B (v2 store).  Run each through
``./collab.sh check pytest-packing --target 'code/src/cultiv/_outer/_run_test.py::<node>'``, in order:

test_legacy_archive (S7) -> test_freeze -> test_audit -> test_injection_fixtures -> test_connection[cell] (8; R1 / R2
/ R6 stream evidence on the evaluation chain, k = 0..6) -> test_circuit[cell] (8; R7 / R8, reads the connection
records) -> test_conversions[cell] (8) -> test_dimension[d] (2; 36 units each, stored per unit) -> test_cell[cell]
(8) -> test_selection[d] (2; common-size table + C_full-conditional bundle) -> test_p2_comparison[d] ->
test_packing[d] (R9 + R10 on the evaluation chain) -> test_selected_connection[cell] (8; only with a current
selection bundle) -> test_manifest.

Launcher (R11): no node starts while any legacy writer lock is held (``_provenance.guard_legacy``); the node runs in
a separate process from the content-addressed, read-only snapshot of ``code/src`` (``_snapshot.create``) through
``_snapshot_bootstrap`` (hash-verifying import finder, worktree paths removed; spawn workers bootstrap the same
way), under its v2 writer lock.  The worktree (pytest) process never writes a v2 record.  The node output goes to
``code/.outer_locks/v2/logs/``; progress to ``code/.outer_locks/v2/progress.jsonl``.  Nodes resume (current
records are skipped) and never assert scientific outcomes; a node process failure fails the generator test.
"""

import json
import subprocess
import time

import pytest

from cultiv._outer import CELLS, DCOLORS, LOCK_DIR
from cultiv._outer import _provenance as pv
from cultiv._outer import _snapshot
from cultiv._outer import _snapshot_bootstrap as sb
from cultiv._outer import _store

CELL_IDS = [f'd{d}-c{c}' for d, c in CELLS]
D_IDS = [f'd{d}' for d in DCOLORS]
LOG_DIR = LOCK_DIR / 'v2' / 'logs'


def _cell(cid: str) -> tuple[int, int]:
    d, c = cid.split('-')
    return int(d[1:]), int(c[1:])


def _launch(name: str, entry: str, args: dict) -> dict:
    pv.guard_legacy('')                      # every legacy writer lock (all families) must be free
    sid, snap = _snapshot.create()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f'{name}-{time.strftime("%Y%m%dT%H%M%S")}-{sid[:12]}.log'
    with pv.v2_lock(name):
        t0 = time.time()
        _store.progress({'node': name, 'event': 'start', 'snapshot_id': sid[:16], 'log': log.name}, pv.V2_PROGRESS_DIR)
        cmd, env = sb.launch_command(snap, entry, args)
        with open(log, 'w') as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True, cwd=str(snap)).returncode
        line = next((x for x in reversed(log.read_text().splitlines()) if x.startswith('OUTER_RESULT ')), None)
        _store.progress({'node': name, 'event': 'done' if rc == 0 else 'failed', 'rc': rc, 'seconds': round(time.time() - t0, 1),
                         'snapshot_id': sid[:16]}, pv.V2_PROGRESS_DIR)
    assert rc == 0 and line is not None, f'{name}: node process failed (rc {rc}); see {log}'
    return json.loads(line[len('OUTER_RESULT '):])


def test_legacy_archive():
    """S7: move the pre-v2 records to outer/legacy/<id>/ (provenance_unverified_legacy); runs only when no legacy
    writer lock is held."""
    from cultiv._outer import _legacy
    with pv.v2_lock('legacy_archive'):
        res = _legacy.archive()
    _store.progress({'node': 'legacy_archive', **{k: v for k, v in res.items() if k != 'archives'}}, pv.V2_PROGRESS_DIR)
    assert not _legacy.verify()


def test_freeze():
    _launch('freeze', 'cultiv._outer._nodes:freeze_entry', {})


def test_audit():
    _launch('audit', 'cultiv._outer._nodes:audit_entry', {})


def test_injection_fixtures():
    _launch('injection_fixtures', 'cultiv._outer._nodes:injection_fixtures_entry', {})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_connection(cell):
    d, c = _cell(cell)
    _launch(f'connection_d{d}_c{c}', 'cultiv._outer._nodes:connection_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_phi(cell):
    d, c = _cell(cell)
    _launch(f'phi_d{d}_c{c}', 'cultiv._outer._phi:phi_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_circuit(cell):
    d, c = _cell(cell)
    _launch(f'circuit_d{d}_c{c}', 'cultiv._outer._evidence_circuit:circuit_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_conversions(cell):
    d, c = _cell(cell)
    _launch(f'conversions_d{d}_c{c}', 'cultiv._outer._evidence_cells:conversions_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('dcolor', D_IDS)
def test_dimension(dcolor):
    _launch(f'dimension_{dcolor}', 'cultiv._outer._evidence_cells:dimension_entry', {'d': int(dcolor[1:])})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_cell(cell):
    d, c = _cell(cell)
    _launch(f'cell_d{d}_c{c}', 'cultiv._outer._evidence_cells:cell_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('dcolor', D_IDS)
def test_selection(dcolor):
    _launch(f'selection_{dcolor}', 'cultiv._outer._evidence_cells:selection_entry', {'d': int(dcolor[1:])})


@pytest.mark.parametrize('dcolor', D_IDS)
def test_p2_comparison(dcolor):
    _launch(f'p2_comparison_{dcolor}', 'cultiv._outer._evidence_cells:p2_comparison_entry', {'d': int(dcolor[1:])})


@pytest.mark.parametrize('dcolor', D_IDS)
def test_packing(dcolor):
    _launch(f'packing_{dcolor}', 'cultiv._outer._evidence_packing:packing_entry', {'d': int(dcolor[1:])})


@pytest.mark.parametrize('cell', CELL_IDS)
def test_selected_connection(cell):
    d, c = _cell(cell)
    _launch(f'selected_connection_d{d}_c{c}', 'cultiv._outer._nodes:selected_connection_entry', {'d': d, 'c': c})


def test_manifest():
    res = _launch('manifest', 'cultiv._outer._nodes:manifest_entry', {})
    _store.progress({'node': 'manifest_status', 'full_goal_complete': res['full_goal_complete'], 'blockers': res['blockers']},
                    pv.V2_PROGRESS_DIR)
