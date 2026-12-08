"""Acceptance of the Stage-0 packing artifact contract (plan-10 R6/R8; metric
``packing_artifact_verify_mismatch_count``, shots=4, seed=0, asserted exactly 0).

Positive: the real directory verifies (format + regeneration recheck), the
fingerprint list equals the plan list, and the Phase-I verification still
passes.  Negative (18, each on a ``tmp_path`` copy, manifest rebuilt where the
case says "hash update"): altered file, deleted file, changed inputs, changed
fingerprint, non-shortest witness, wrong map, sign tamper, classification
tamper, measurement-list tamper, tool_error, not_run, required record deleted,
unknown without evidence, disallowed unknown reason, declared/derived mismatch,
logical record inside a detector, forged F_S coefficients with certified TC
(rejected by the (a) GF(2) coefficient check), and a certified F_S row whose
membership is the input logical Z_L with records=[] and the default-state
tableau sign (rejected by the (b) signed has_flow membership check).  For the
last case the test also confirms its premise: the default-state expectation is
±1 and the auxiliary tableau check alone accepts the forged membership.
A negative case that is NOT rejected counts as one mismatch.
"""

import collections
import json
import os
import shutil
from pathlib import Path

from cultiv import _packing_artifacts as pa
from cultiv import _phase1_artifacts as art
from cultiv._construction import _common_interface as ci

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()

PLAN_FINGERPRINT_FILES = (
    'cultiv/_patch_packing.py', 'cultiv/_patch_packing_run_test.py', 'cultiv/_construction/_common_interface.py',
    'cultiv/_construction/_common_interface_run_test.py', 'cultiv/_packing_artifacts.py', 'cultiv/_ic_packing.py',
    'cultiv/_decoding/_shared_qubit_sampler.py', 'cultiv/_construction/_surface_code.py',
    'cultiv/_construction/_escape_stage.py', 'cultiv/_construction/_color_code.py',
    'cultiv/_construction/_cultivation_stage.py', 'cultiv/_construction/_injection_stage.py',
    'cultiv/_construction/_integration.py', 'gen/_chunk/_stabilizer_code.py', 'gen/_chunk/_pauli_map.py',
    'gen/_chunk/_tile.py', 'gen/_chunk/_patch.py', 'gen/_chunk/_chunk.py', 'gen/_chunk/_chunk_compiler.py',
    'gen/_chunk/_flow.py', 'gen/_chunk/_builder.py',
)


def _record_metrics(values: dict[str, float]) -> None:
    for k, v in values.items():
        _METRICS[k] = v
    path = os.environ.get('COLLAB_METRICS_FILE')
    if not path:
        return
    p = Path(path)
    try:
        metrics = dict(json.loads(p.read_text()).get('metrics', {}))
    except (OSError, ValueError):
        metrics = {}
    metrics.update({k: float(v) for k, v in _METRICS.items()})
    p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')


def _copy(tmp: Path, name: str) -> Path:
    assert (pa.PACKING_DIR / pa.MANIFEST_NAME).exists(), 'generate the packing artifacts first'
    dst = tmp / name
    shutil.copytree(pa.PACKING_DIR, dst)
    return dst


def _rewrite(path: Path, mutate) -> None:
    payload = art.read_artifact(path)
    mutate(payload)
    art.write_artifact(path, payload)


def _rec(payload: dict, key: str) -> dict:
    return next(r for r in payload['data']['records'] if r['key'] == key)


def _non_shortest_witness(p: dict) -> None:
    rec = _rec(p, 'gate/5x5')
    code = ci.typed_code(5, 5, 'A', 'standard')
    col = {(0, v) for v in range(5)}
    tile = next(t for t in code.tiles if t.basis == 'X' and t.measure == (2.5, 1.5))
    longer = sorted(col ^ set(tile.support))
    assert ci.verify_logical_witness(code, 'X', longer)['ok'] and len(longer) == 9
    row = rec['codes']['A/standard']['distances']['X']
    row.update(value=9, lower_bound=9, upper_bound=9, witness=[list(q) for q in longer])


def _wrong_map(p: dict) -> None:
    c = _rec(p, 'candidates/5x5/H1')['certificate']
    c['certificates']['X']['output_class'] = [1, 0]
    c['logical_map']['X'] = 'X'


def _sign_tamper(p: dict) -> None:
    c = _rec(p, 'candidates/5x5/D1')['certificate']['certificates']['X']
    c['sign'] = -c['sign']


def _classification(p: dict) -> None:
    _rec(p, 'candidates/5x5/D1')['channel_validity'] = 'information_loss'


def _measurement_list(p: dict) -> None:
    st = _rec(p, 'candidates/5x5/D1')['stages'][0]
    first = st['paulis'][0]
    st['paulis'] = [[e] for e in first] + st['paulis'][1:]


def _tool_error(p: dict) -> None:
    rec = _rec(p, 'gate/3x3')
    rec['execution_status'] = 'tool_error'
    rec['error'] = 'synthetic: deliberately recorded tool failure'


def _not_run(p: dict) -> None:
    rec = _rec(p, 'candidates/5x7/BR_c1')
    rec['execution_status'] = 'not_run'


def _delete_required(p: dict) -> None:
    p['data']['records'] = [r for r in p['data']['records'] if r['key'] != 'protection/5x5/H1']


def _unknown_without_evidence(p: dict) -> None:
    s = _rec(p, 'protection/5x5/H1')['bases']['X']['search']
    s.update(status='unknown_within_limits', reason='search_limit', weight=None)
    s.pop('evidence', None)
    s.pop('witness', None)


def _disallowed_reason(p: dict) -> None:
    s = _rec(p, 'protection/5x5/H1')['bases']['X']['search']
    s.update(status='unknown_within_limits', reason='gave_up', weight=None, evidence={'message': 'synthetic'})
    s.pop('witness', None)


def _declared_mismatch(p: dict) -> None:
    _rec(p, 'candidates/5x5/D1')['declared'] = {'q_reset': [], 'q_removed': [[0, 0]]}


def _detector_logical(p: dict) -> None:
    chk = _rec(p, 'protection/5x5/H1')['bases']['X']['checks']
    chk['detector_records'][0] = sorted(chk['detector_records'][0] + [chk['r_in']])


def _forged_fs(p: dict) -> None:
    rec = _rec(p, 'candidates/5x5/D1')
    rec['transfer_certification'] = 'certified'
    rec['transfer']['reasons'] = []
    row = rec['transfer']['per_stage'][0]
    row['family'] = 'F_S'
    row.pop('reason', None)
    for m in row['memberships']:
        m.update(in_S_t=True, records=[0], sign=1)


_LOGICAL_FORGERY: dict = {}


def _forged_fs_logical(p: dict) -> None:
    """D1's measured tiles are random in the default state (tableau would already reject a forgery), so the
    forged membership is the input logical Z_L: deterministic in |0...0>, not in the code stabilizer group."""
    rec = _rec(p, 'candidates/5x5/D1')
    chan = ci.candidate_channel('5x5', 'D1')
    tiles = [t.pauli for t in chan['codes'][0].tiles]
    mem = {'pauli': ci.pj(chan['codes'][0].logical_z), 'in_S_t': True, 'records': [], 'resets': [], 'sign': 1,
           'record': len(tiles)}
    probe = ci.fs_membership_checks(tiles, chan['stages'], 0, 0, mem)
    exps = sorted(set(probe['tableau_expectations']))
    deterministic = len(exps) == 1 and exps[0] in (1, -1)
    mem['sign'] = int(exps[0]) if deterministic else 1
    chk = ci.fs_membership_checks(tiles, chan['stages'], 0, 0, mem)
    _LOGICAL_FORGERY.update(default_expectations=probe['tableau_expectations'], deterministic=deterministic,
                            sign=mem['sign'],
                            tableau_alone_passes=chk['tableau_auxiliary'],
                            has_flow_rejects=not chk['signed_has_flow_membership'],
                            gf2_rejects=not chk['gf2_coefficients'])
    rec['transfer_certification'] = 'certified'
    rec['transfer']['reasons'] = []
    row = rec['transfer']['per_stage'][0]
    row['family'] = 'F_S'
    row.pop('reason', None)
    row['memberships'] = [mem]


# (label, artifact, mutate or None for file-level, rebuild manifest, recheck, expected message fragment)
NEGATIVES = [
    ('altered_file', pa.NEGATIVES_NAME, lambda p: p['data'].__setitem__('note', 'tampered'), False, False, 'sha256 differs'),
    ('deleted_file', pa.gate_name('4x4'), None, False, False, 'required artifact missing'),
    ('changed_inputs', pa.gate_name('3x3'), lambda p: p['inputs'].__setitem__('W', 4), True, False, 'inputs differ'),
    ('changed_fingerprint', pa.gate_name('3x5'),
     lambda p: p['source_fingerprint'].__setitem__('combined', '0' * 64), True, False, 'fingerprint differs'),
    ('non_shortest_witness', pa.gate_name('5x5'), _non_shortest_witness, True, True, 'independent BFS'),
    ('wrong_map_hash_updated', pa.candidates_name('5x5'), _wrong_map, True, True, 'differs from regeneration'),
    ('sign_tamper', pa.candidates_name('5x5'), _sign_tamper, True, True, 'fails stim has_flow'),
    ('classification_tamper', pa.candidates_name('5x5'), _classification, True, True, 'differs from regeneration'),
    ('measurement_list_tamper', pa.candidates_name('5x5'), _measurement_list, True, True,
     'operation/measurement list differs'),
    ('tool_error', pa.gate_name('3x3'), _tool_error, True, False, 'execution_status tool_error'),
    ('not_run', pa.candidates_name('5x7'), _not_run, True, False, 'execution_status not_run'),
    ('required_record_deleted', pa.protection_name('5x5'), _delete_required, True, False, 'required analysis missing'),
    ('unknown_without_evidence', pa.protection_name('5x5'), _unknown_without_evidence, True, False,
     'without analysis/limit evidence'),
    ('disallowed_unknown_reason', pa.protection_name('5x5'), _disallowed_reason, True, False, 'disallowed reason'),
    ('declared_derived_mismatch', pa.candidates_name('5x5'), _declared_mismatch, True, False,
     'declared footprint sets differ'),
    ('detector_logical_record', pa.protection_name('5x5'), _detector_logical, True, False,
     'detector contains a logical boundary record'),
    ('forged_fs_certified', pa.candidates_name('5x5'), _forged_fs, True, True, '(a) GF(2) coefficient check failed'),
    ('forged_fs_default_state_logical', pa.candidates_name('5x5'), _forged_fs_logical, True, True,
     '(b) signed has_flow membership'),
]


def test_packing_artifact_contract(tmp_path):
    mismatches = 0
    notes = []
    if tuple(pa.FINGERPRINT_FILES) != PLAN_FINGERPRINT_FILES:
        mismatches += 1
        notes.append('fingerprint list differs from the plan list')
    report = pa.verify(recheck=True)
    if not report.ok:
        mismatches += 1
        notes.append(f'positive verification failed: {report.problems[:5]}')
    phase1 = art.verify(check_solutions=False, check_witnesses=False)
    if not phase1.ok:
        mismatches += 1
        notes.append(f'Phase-I verification failed: {phase1.problems[:3]}')
    results = {}
    for label, name, mutate, rebuild, recheck, fragment in NEGATIVES:
        d = _copy(tmp_path, label)
        if mutate is None:
            (d / name).unlink()
        else:
            _rewrite(d / name, mutate)
        if rebuild:
            pa.build_manifest(d)
        r = pa.verify(d, recheck=[name] if recheck else False)
        rejected = (not r.ok) and any(fragment in p for p in r.problems)
        results[label] = {'rejected': rejected, 'matching': [p for p in r.problems if fragment in p][:2],
                          'problems': r.problems[:4]}
        if not rejected:
            mismatches += 1
            notes.append(f'{label} not rejected as expected ({fragment!r}): {r.problems[:3]}')
    lf = dict(_LOGICAL_FORGERY)
    if not (lf.get('deterministic') and lf.get('tableau_alone_passes') and lf.get('has_flow_rejects')):
        mismatches += 1
        notes.append(f'forged_fs_default_state_logical premise failed (±1 default expectation, tableau alone '
                     f'accepts, has_flow rejects): {lf}')
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        Path(path).with_name('packing_artifacts_report.json').write_text(
            json.dumps({'negatives': results, 'logical_forgery_premise': lf, 'notes': notes,
                        'positive_ok': report.ok}, indent=1, default=str) + '\n')
    _record_metrics({'packing_artifact_verify_mismatch_count': mismatches})
    print(f'[packing artifacts] mismatches={mismatches} notes={notes}')
    assert len(NEGATIVES) == 18
    observed = mismatches
    assert observed == 0
