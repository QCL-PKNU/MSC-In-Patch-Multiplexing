"""Generator nodes of the plan-16 four-sided work.  Run each through
``./collab.sh check pytest-packing --target 'code/src/cultiv/_outer/_four_run_test.py::<node>'``.

Implemented so far:

* ``test_top_only_pin`` (S0): ``code/.outer_locks/v2/top_only_source_pin.json`` -- for every execution snapshot
  that produced a top-only (pre-plan-16) v2 record, the sha256 of every ``cultiv/_outer`` file of that snapshot
  (from the snapshot manifest, i.e. the exact bytes that ran) and the record kinds / counts it produced.  Written
  once; a rerun verifies the stored pin against the snapshots and never rewrites it.

* ``test_four_patch[d-c]`` (S3 / S5): the corner record (kind four_patch, key {d, c}) -- G_pad candidates theta 1 /
  2 with checks 0-5 (``_four_geometry.corner_candidate``) and the negative controls.
* ``test_four_footprint[d]``: the common footprint (kind four_patch, key {d, footprint: common}) from the four
  current corner records.

* ``test_four_case[d-c-s]`` (S6, plan-33 S5): the final interface row (5) (kind four_interface, key {d, c, side})
  from the common layout (4) and its evaluation (3) (``_four_interface.case_entry`` -> ``_four_seam.final_entry``);
  grafted sides are TCMS rows; G_ext is a historical diagnostic only.

plan-33 (rev 6) nodes (``_four_seam``):

* ``test_seam_witness``: M0 evidence ``code/docs/outer/tcms_m0_d3c0W.json`` (historical G_ext diagnosis, class-capture
  certificates of the eight grafted sides and the regular negative controls).
* ``test_four_reservation[d]`` (1), ``test_four_layout_candidate[d-side-cand]`` (2), ``test_four_eval[d-c-side-cand]`` (3;
  needs (2); plan-33 rev 15: evaluated against the tentative four-neighbour context built from the stored (2)
  records, with the TCMS search state resumed from ``code/.outer_locks/tcms`` under its exact key),
  ``test_four_layout[d]`` (4; made once, blocked while a needed (3) is missing).
* ``test_actual_instance_control[d3-c0-{N,S,E}-g1o0kA-k{0,1}]`` (rev 15-19): the regular-seam actual instance, one k
  per node, 15 merge rounds (records the outcome in ``code/docs/outer/tcms_actual_instance_*.json``, never asserted);
  ``test_four_eval`` passes heavy / window / unit / ctx / checkpoint_dir explicitly (``eval_entry``).

The remaining four-sided nodes (test_four_retry, test_four_timeline, test_four_phi,
test_four_policy_decoder_injection, test_four_p2_comparison, test_four_packing, test_four_manifest) are added with
their modules (plan-16 S4-S12); nodes never assert scientific outcomes.
"""

import json

import pytest

from cultiv._outer import CELLS, DCOLORS, LOCK_DIR
from cultiv._outer import _provenance as pv
from cultiv._outer import _snapshot
from cultiv._outer._run_test import _cell, _launch

PIN = LOCK_DIR / 'v2' / 'top_only_source_pin.json'


def top_only_pin() -> dict:
    st = pv.V2Store(snapshot_root=_snapshot.default_root())
    per_snap: dict[str, dict] = {}
    for p in sorted(st.dir.glob('*.json')) if st.dir.exists() else []:
        if p.name == pv.MANIFEST:
            continue
        env = st.read_path(p)
        if env['kind'] not in pv.TOP_ONLY_KINDS:
            continue
        row = per_snap.setdefault(env['snapshot_id'], {'kinds': {}})
        row['kinds'][env['kind']] = row['kinds'].get(env['kind'], 0) + 1
    for sid, row in per_snap.items():
        snap = _snapshot.default_root() / sid
        row['snapshot_verifies'] = not _snapshot.verify(snap) if snap.is_dir() else False
        man = _snapshot.read_manifest(snap) if snap.is_dir() else {'files': {}}
        row['outer_files'] = {k: v for k, v in sorted(man['files'].items()) if k.startswith('cultiv/_outer/')}
    return {'rule': 'top-only (pre-plan-16) records are historical; these are the exact cultiv/_outer bytes that produced them',
            'snapshots': per_snap}


def test_top_only_pin():
    pin = top_only_pin()
    assert pin['snapshots'], 'no top-only v2 record found'
    assert all(r['snapshot_verifies'] for r in pin['snapshots'].values()), 'a producing snapshot does not verify'
    if PIN.exists():
        assert json.loads(PIN.read_text()) == json.loads(json.dumps(pin)), 'stored top-only pin differs from the snapshots'
        return
    PIN.parent.mkdir(parents=True, exist_ok=True)
    tmp = PIN.with_name(PIN.name + '.tmp')
    tmp.write_text(json.dumps(pin, indent=1, sort_keys=True) + '\n')
    tmp.replace(PIN)


@pytest.mark.parametrize('cell', [f'd{d}-c{c}' for d, c in CELLS])
def test_four_patch(cell):
    d, c = _cell(cell)
    _launch(f'four_patch_d{d}_c{c}', 'cultiv._outer._four_geometry:patch_entry', {'d': d, 'c': c})


@pytest.mark.parametrize('dcolor', [f'd{d}' for d in DCOLORS])
def test_four_footprint(dcolor):
    # plan-33 A4: the footprint's inputs are bound to the four current corner digests
    _launch(f'four_footprint_{dcolor}', 'cultiv._outer._store:linked_footprint_entry', {'d': int(dcolor[1:])})


def test_gext_review_archive():
    """plan-28 S5 / S7: the current review outputs (``gext_review_d3.json``, ``gext_review_d5.json``,
    ``gext_review_pack.md``) are copied byte for byte to ``code/.outer_locks/gext_review_archive/<name>-<sha256[:16]>``
    with an append-only index (non_current) before any regeneration.  Never asserts a scientific outcome."""
    _launch('gext_review_archive', 'cultiv._outer._four_interface:gext_review_archive_entry', {})


def test_gext_review_d3():
    """plan-26 S3d/S3e, plan-28 D5: G_ext run to its end (unit by unit from the checkpoints) on every candidate patch of
    the four d3 grafted sides, the per-patch review V2-V8 / E1, the side verdicts (``code/docs/outer/gext_review_d3.json``,
    the previous bytes archived first); checkpoints under ``code/.outer_locks/gext``."""
    _launch('gext_review_d3', 'cultiv._outer._four_interface:gext_review_entry', {'d': 3})


def test_gext_review_d5():
    _launch('gext_review_d5', 'cultiv._outer._four_interface:gext_review_entry', {'d': 5})


def test_seam_witness():
    _launch('seam_witness', 'cultiv._outer._four_seam:m0_entry', {})


@pytest.mark.parametrize('dcolor', [f'd{d}' for d in DCOLORS])
def test_four_reservation(dcolor):
    _launch(f'four_reservation_{dcolor}', 'cultiv._outer._four_seam:reservation_entry', {'d': int(dcolor[1:])})


_SEAM_CANDS = [f'g{g}o{o}k{k}' for g in (1, 2, 3) for o in ('0', 'm1', 'p1') for k in 'AB']     # plan-33 rev 10: 18 placements


def test_obstruction_review():
    """A2 (R-OB): ``code/docs/outer/tcms_obstruction_review.json`` (coverage, F_A^reach, certificate v2, G-OB)."""
    _launch('obstruction_review', 'cultiv._outer._four_seam:obstruction_review_entry', {})


def test_source_dag_audit():
    """A4 (R-DAG): ``code/docs/outer/tcms_dag_audit.json`` (parents, kind fingerprints, non-v2 evidence, order)."""
    _launch('source_dag_audit', 'cultiv._outer._four_seam:source_dag_audit_entry', {})


@pytest.mark.parametrize('lc', [f'd{d}-{s}-{k}' for d in DCOLORS for s in 'NSEW' for k in _SEAM_CANDS])
def test_four_layout_candidate(lc):
    d, s, k = lc.split('-')
    _launch(f'four_layout_candidate_{d}_{s}_{k}', 'cultiv._outer._four_seam:layout_candidate_entry', {'d': int(d[1:]), 'side': s, 'cand': k})


@pytest.mark.parametrize('ev', [f'd{d}-c{c}-{s}-{k}' for d, c in CELLS for s in 'NSEW' for k in _SEAM_CANDS])
def test_four_eval(ev):
    dc, cc, s, k = ev.split('-')
    _launch(f'four_eval_{dc}_{cc}_{s}_{k}', 'cultiv._outer._four_seam:eval_entry', {'d': int(dc[1:]), 'c': int(cc[1:]), 'side': s, 'cand': k})


@pytest.mark.parametrize('ai', [f'd3-c0-{s}-g1o0kA-k{k}' for s in 'NSE' for k in (0, 1)])
def test_actual_instance_control(ai):
    """plan-33 rev 15-19 S8: the actual instance of a regular seam (15 merge rounds, nonzero neighbour phases, prefix
    contract, physical frame, P-N flow certificate, window ledger) for one k per node ->
    ``code/docs/outer/tcms_actual_instance_<...>_k<k>.json``.  Records the outcome only (never asserted)."""
    dc, cc, s, cand, kk = ai.split('-')
    _launch(f'actual_instance_{dc}_{cc}_{s}_{cand}_{kk}', 'cultiv._outer._four_seam:actual_instance_control_entry',
            {'d': int(dc[1:]), 'c': int(cc[1:]), 'side': s, 'cand': cand, 'k': int(kk[1:])})


@pytest.mark.parametrize('dcolor', [f'd{d}' for d in DCOLORS])
def test_four_layout(dcolor):
    _launch(f'four_layout_{dcolor}', 'cultiv._outer._four_seam:layout_entry', {'d': int(dcolor[1:])})


@pytest.mark.parametrize('case', [f'd{d}-c{c}-{s}' for d, c in CELLS for s in 'NSEW'])
def test_four_case(case):
    """S6 / plan-33 S5: the final (d, c, s) row (5) from the common layout (4) and its evaluation (3)."""
    dc, side = case.rsplit('-', 1)
    d, c = _cell(dc)
    _launch(f'four_case_d{d}_c{c}_{side}', 'cultiv._outer._four_interface:case_entry', {'d': d, 'c': c, 'side': side})
