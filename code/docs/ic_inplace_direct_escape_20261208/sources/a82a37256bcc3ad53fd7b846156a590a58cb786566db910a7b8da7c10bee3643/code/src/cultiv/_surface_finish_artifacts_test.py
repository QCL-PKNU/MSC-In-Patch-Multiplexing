"""Acceptance of the surface-finish artifact contract (plan-26 R6; metric ``surface_finish_artifact_verify_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

Positive: the real inventory verifies (format, fingerprint, inputs, labels, every judgement re-derived,
fixtures and signed generators regenerated from the current sources).  Negatives on ``tmp_path`` copies
(manifest rebuilt so file hashes match): (1) a preparation-mask verdict flipped, (2) an adopted bundle with
mismatched chain dimensions, (3) (r) replacement candidates with policy_adopted_cell true, (4) an unresolved
bundle presented as complete_scoped, (5) an unresolved smaller dimension written as failed with a
minimality claim, (6) a candidate marked pass without an all-pass syndrome-closure window; plus a forbidden
label, an altered file and a fingerprint change; decoder forgeries (availability flipped, a certificate using
an edge outside the stored G_load, a parallel-observable conflict as a pass status, a ledger not covering the
DEM, T0 labelled production, gap used for acceptance, a new-region detector in the frozen mask, availability
without a stored ledger); the 768-domain / Y forgeries (a bundle with the former 384 domain, a two-token BR
rotation id, a Y reconciliation that is not consistent labelled as a pass, a tampered reference relation
R_ref caught by recomputation) and a progress file inside SF_DIR; the evaluation-chain forgeries (an exchanged
winner with an identity normalisation, the unnormalised fallback presented as a complete comparison or as
adopted, a no-seam phase counted as evaluated).  A negative that is not rejected counts as one mismatch.
``test_writer_lock`` checks the single-writer lock with an independent holder process.
"""

import collections
import copy
import json
import os
import shutil
from pathlib import Path

from cultiv import _phase1_artifacts as p1
from cultiv import _surface_finish_artifacts as sfa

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
        p.with_name('surface_finish_artifact_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def _copy_dir(tmp_path: Path, tag: str) -> Path:
    dst = tmp_path / tag
    shutil.copytree(sfa.SF_DIR, dst)
    return dst


def _rewrite(directory: Path, name: str, fn) -> None:
    payload = p1.read_artifact(directory / name)
    fn(payload)
    p1.write_artifact(directory / name, payload)
    sfa.build_manifest(directory, generator='forgery')


def test_surface_finish_artifacts(tmp_path):
    import time
    probs: list[str] = []
    rep: dict = {}
    t0 = time.time()
    real = sfa.verify(sfa.SF_DIR, recheck=True)
    rep['real'] = {'ok': real.ok, 'problems': real.problems[:20], 'seconds': round(time.time() - t0, 1)}
    if not real.ok:
        probs.append(f'real inventory: {real.problems[:5]}')
    forgeries = {}

    def flip_policy(pl):
        pm = pl['data']['preparation_mask_contract']
        pm['policy_adopted_cell'] = not pm['policy_adopted_cell']

    def dims_mismatch(pl):
        pl['data']['adopted_bundle'] = {'dimension': '15x15', 'chains': {'0': {'dimension': [15, 15], 'certified': True, 'cid': 'x', 'rid': 'identity'},
                                                                          '1': {'dimension': [15, 16], 'certified': True, 'cid': 'x', 'rid': 'identity'}}}
        pl['data']['common_size_table']['common_size_adopted'] = '15x15'

    def r_with_policy(pl):
        pm = pl['data']['preparation_mask_contract']
        pm['replacement_candidates'] = [1]
        pm['all_operational'] = True
        pm['B1'] = pm['B2'] = pm['B3'] = True
        pm['policy_adopted_cell'] = True

    def complete_forged(pl):
        pl['summary']['complete_scoped']['complete_scoped'] = True

    def minimality_forged(pl):
        tab = pl['data']['common_size_table']
        for row in tab['rows']:
            if row['status'] == 'unresolved':
                row['status'] = 'failed'
                for k in row['per_winner']:
                    row['per_winner'][k] = 'failed'
        tab['minimality'] = 'minimal_within_family'

    def pass_without_window(pl):
        rows = pl['data']['candidates']
        r = next((x for x in rows if x['status'] != 'pass'), rows[0])
        r['status'] = 'pass'
        r.setdefault('window', {})['all_pass'] = False

    def forbidden_label(pl):
        pl['data']['label'] = 'success'

    def extrapolated_failed(pl):
        # a winner marked failed from the representative-target extrapolation (no E0-E3 basis per chain)
        log = pl['data']['witness_transfer_log']
        log.append({'dimension': '15x15', 'corner': 2, 'cid': 'x', 'rid': None, 'eliminated': True,
                    'basis': 'representative_no_normalisation'})

    def evaluation_chain_adopted(pl):
        pl['data']['chain_status'] = 'adopted'
        pl['data']['interface_built'] = True
        pl['data']['chain'] = dict(pl['data'].get('chain') or {}, source='default_evaluation_chain')

    def zero_chain_complete(pl):
        # a completed bundle with zero evaluated / certified chains
        pl['data']['adopted_bundle'] = {'dimension': '15x15', 'chains': {}}
        pl['data']['common_size_table']['common_size_adopted'] = '15x15'

    def c_full_from_diagnostic(pl):
        pl['data']['c_full_diagnostics']['acceptance_status'] = 'certified_by_D-glob'

    def mapping_replaced(pl):
        det = pl['data'].get('per_dimension_detail', {})
        key = next(iter(det))
        c = next(iter(det[key]))
        det[key][c].setdefault('chains', []).append({'cid': 'x', 'rid': 'identity', 'status': 'certified',
                                                      'C_full': {'status': 'evaluated', 'acceptance_status': 'D-code'}})

    def p3_without_reinjection(pl):
        pl['data']['p3_table']['graphlike'] = {'weight': 3, 'status': 'upper_bound_reinjected', 'reinjection': {'verified': False}}

    def p3_counterexample_unmapped(pl):
        pl['data']['p3_table']['p2_counterexamples'] = 1
        pl['data']['p3_table']['p2_counterexample_check'] = 'not_evaluated'

    def _mf(pl):
        return pl['data']['decoder_ledger']['mechanisms']

    def dec_available_flipped(pl):
        aud = pl['data']['decoder_audit']
        aud['decode_available'] = not aud.get('decode_available')

    def dec_cert_outside_load(pl):
        mf = _mf(pl)
        i = next(k for k, c in enumerate(mf['cert_len']) if c > 0)
        mf['cert_flat'][sum(max(x, 0) for x in mf['cert_len'][:i])] = len(pl['data']['decoder_ledger']['g_load']['a'])

    def dec_conflict_as_pass(pl):
        mf = _mf(pl)
        i = next(k for k, c in enumerate(mf['cert_len']) if c > 0)
        mf['status'][i] = 'c'                       # 'parallel_obs_conflict accepted' is not a status

    def dec_not_covering(pl):
        mf = _mf(pl)
        i = len(mf['dets_len']) - 1
        del mf['dets_flat'][len(mf['dets_flat']) - mf['dets_len'][i]:]
        if mf['cert_len'][i] > 0:
            del mf['cert_flat'][len(mf['cert_flat']) - mf['cert_len'][i]:]
        for k in ('dets_len', 'obs', 'p', 'class', 'primary', 'status', 'cert_len'):
            del mf[k][i]

    def dec_t0_production(pl):
        pl['data']['decoder_audit']['pkeep']['production_decoder'] = 'T0'

    def dec_gap_acceptance(pl):
        pl['data']['decoder_audit']['gap_diagnostic']['role'] = 'acceptance'

    def dec_new_region_mask(pl):
        led = pl['data']['decoder_ledger']
        led['frozen_mask'] = sorted(set(led['frozen_mask']) | {led['new_region'][0]})

    def dec_fixture_only(pl):
        pl['data'].pop('decoder_ledger', None)
        pl['data']['decoder_audit']['decode_available'] = True

    def bundle_rot_domain_384(pl):
        # the former 384 normalisation domain (no odd axis) in the inputs and in a stored domain record
        pl['inputs']['rot_domain'] = 384
        doms = pl['data']['normalisation_domains']
        key = next(k for k, v in doms.items() if isinstance(v, dict) and v.get('D0') != 1)
        doms[key]['D0'] = 384

    def bundle_two_token_rid(pl):
        # a rotation id in the former two-token BR grammar
        pl['data']['bundle_search_log'].append({'dimension': '15x15', 'corner': 1, 'cid': 'x', 'rid': 'Nf|BR:sync,CW|r2|keep',
                                                'status': 'unresolved', 'reasons': [], 'seconds': 0})

    def y_false_pass(pl):
        # a Y reconciliation that is not consistent, labelled as a pass
        ys = pl['data']['y_sign_reconciliation']
        ys['status'] = 'inconsistent'
        pl['data']['y_sign_ok'] = True

    def y_reference_tampered(pl):
        # the stored reference relation's sign flipped (the verifier recomputes R_ref)
        ys = pl['data']['y_sign_reconciliation']
        ys.setdefault('R_ref', {})['b'] = 1 - int(ys['R_ref'].get('b') or 0)

    def exchanged_identity(pl):
        # an exchanged winner's evaluation chain recorded with the identity normalisation (the former fallback)
        pl['data']['chain'] = dict(pl['data'].get('chain') or {}, rid='identity')

    def unnormalised_complete(pl):
        # the unnormalised fallback presented as a normalised, complete comparison
        pl['data']['chain'] = dict(pl['data'].get('chain') or {}, rid='unnormalised', normalisation_status='missing_no_constructed_rot')
        pl['data']['chain_normalised'] = True
        pl['data']['comparison_complete'] = True
        pl['data']['incomplete_reasons'] = []

    def unnormalised_adopted(pl):
        # the unnormalised fallback labelled adopted (its completeness fields left consistent)
        pl['data']['chain'] = dict(pl['data'].get('chain') or {}, rid='unnormalised', normalisation_status='missing_no_constructed_rot',
                                   source='adopted_bundle')
        pl['data']['chain_status'] = 'adopted'
        pl['data']['interface_built'] = True
        pl['data']['chain_normalised'] = False
        pl['data']['comparison_complete'] = False
        pl['data']['incomplete_reasons'] = ['normalisation: missing_no_constructed_rot']

    def no_seam_counted_evaluated(pl):
        # a phase without a seam (no evaluation) counted as an evaluated phase; counts kept consistent
        rows = pl['data']['c_full_diagnostics']['rows']
        rows['0'] = {'phase': 0, 'status': 'evaluated'}
        n = sum(1 for r in rows.values() if r.get('status') == 'evaluated')
        pl['data']['phases_evaluated'] = n
        pl['data']['comparison_complete'] = bool(pl['data'].get('chain_normalised')) and n == 6
        pl['data']['incomplete_reasons'] = pl['data'].get('incomplete_reasons') or ['x']

    cases = [('judgement_flipped', sfa.circuit_name(3, 0), flip_policy),
             ('exchanged_identity_normalisation', sfa.circuit_name(3, 1), exchanged_identity),
             ('unnormalised_comparison_complete', sfa.circuit_name(5, 2), unnormalised_complete),
             ('unnormalised_labelled_adopted', sfa.circuit_name(3, 3), unnormalised_adopted),
             ('no_seam_counted_evaluated', sfa.circuit_name(5, 3), no_seam_counted_evaluated),
             ('decoder_available_flipped', sfa.circuit_name(3, 1), dec_available_flipped),
             ('decoder_certificate_outside_g_load', sfa.circuit_name(3, 2), dec_cert_outside_load),
             ('decoder_conflict_as_pass', sfa.circuit_name(3, 3), dec_conflict_as_pass),
             ('decoder_ledger_not_covering', sfa.circuit_name(5, 0), dec_not_covering),
             ('decoder_t0_as_production', sfa.circuit_name(5, 1), dec_t0_production),
             ('decoder_gap_as_acceptance', sfa.circuit_name(5, 2), dec_gap_acceptance),
             ('decoder_new_region_in_mask', sfa.circuit_name(5, 3), dec_new_region_mask),
             ('decoder_fixture_only_available', sfa.circuit_name(3, 0), dec_fixture_only), ('bundle_dimension_mismatch', sfa.bundle_name(3), dims_mismatch),
             ('r_candidates_with_policy', sfa.circuit_name(3, 1), r_with_policy), ('unresolved_complete_scoped', sfa.MANIFEST_NAME, complete_forged),
             ('unresolved_to_failed_minimality', sfa.bundle_name(5), minimality_forged), ('pass_without_window', sfa.cell_name(3, 0), pass_without_window),
             ('forbidden_label', sfa.cell_name(5, 2), forbidden_label),
             ('extrapolated_failed', sfa.bundle_name(3), extrapolated_failed),
             ('evaluation_chain_adopted', sfa.circuit_name(5, 0), evaluation_chain_adopted),
             ('zero_chain_complete', sfa.bundle_name(5), zero_chain_complete),
             ('c_full_from_diagnostic_model', sfa.circuit_name(3, 2), c_full_from_diagnostic),
             ('mapping_unresolved_replaced', sfa.bundle_name(3), mapping_replaced),
             ('p3_upper_bound_without_reinjection', sfa.circuit_name(5, 1), p3_without_reinjection),
             ('p3_counterexample_without_p2_mapping', sfa.circuit_name(5, 3), p3_counterexample_unmapped),
             ('bundle_rot_domain_384', sfa.bundle_name(3), bundle_rot_domain_384),
             ('bundle_two_token_rot_id', sfa.bundle_name(5), bundle_two_token_rid),
             ('y_inconsistent_labelled_pass', sfa.circuit_name(3, 1), y_false_pass),
             ('y_reference_relation_tampered', sfa.circuit_name(3, 2), y_reference_tampered)]
    # the reference-tamper forgery is caught by recomputing R_ref (recheck of that one artifact)
    recheck_for = {'y_reference_relation_tampered'}
    for tag, name, fn in cases:
        try:
            dst = _copy_dir(tmp_path, tag)
            if name == sfa.MANIFEST_NAME:
                payload = p1.read_artifact(dst / name)
                fn(payload)
                p1.write_artifact(dst / name, payload)
            else:
                _rewrite(dst, name, fn)
            rpt = sfa.verify(dst, recheck=[name] if tag in recheck_for else False)
            forgeries[tag] = {'rejected': not rpt.ok, 'problems': rpt.problems[:3]}
        except Exception as ex:  # noqa: BLE001
            forgeries[tag] = {'rejected': False, 'error': f'{type(ex).__name__}: {ex}'}
        if not forgeries[tag]['rejected']:
            probs.append(f'forgery {tag} not rejected')
    # file-level: altered bytes without a manifest rebuild; fingerprint change
    dst = _copy_dir(tmp_path, 'altered_file')
    payload = p1.read_artifact(dst / sfa.FIXTURES_NAME)
    payload['data']['tampered'] = True
    p1.write_artifact(dst / sfa.FIXTURES_NAME, payload)
    rpt = sfa.verify(dst, recheck=False)
    forgeries['altered_file'] = {'rejected': not rpt.ok, 'problems': rpt.problems[:3]}
    if rpt.ok:
        probs.append('altered file not rejected')
    dst = _copy_dir(tmp_path, 'fingerprint')
    payload = p1.read_artifact(dst / sfa.CONTRACT_NAME)
    payload['source_fingerprint']['combined'] = '0' * 64
    p1.write_artifact(dst / sfa.CONTRACT_NAME, payload)
    sfa.build_manifest(dst, generator='forgery')
    rpt = sfa.verify(dst, recheck=False)
    forgeries['fingerprint'] = {'rejected': not rpt.ok, 'problems': rpt.problems[:3]}
    if rpt.ok:
        probs.append('fingerprint change not rejected')
    # a progress file inside the closed inventory directory (progress reporting belongs outside SF_DIR)
    dst = _copy_dir(tmp_path, 'progress_in_sf_dir')
    (dst / 'surface_finish_progress.jsonl').write_text('{"done": 1}\n')
    rpt = sfa.verify(dst, recheck=False)
    forgeries['progress_file_in_sf_dir'] = {'rejected': not rpt.ok, 'problems': rpt.problems[:3]}
    if rpt.ok:
        probs.append('progress file inside SF_DIR not rejected')
    rep['forgeries'] = forgeries
    rep['fingerprint_files'] = list(sfa.FINGERPRINT_FILES)
    rep['seconds'] = round(time.time() - t0, 1)
    _record('surface_finish_artifact_verify_mismatch_count', probs, rep)


_HOLDER = '''
import contextlib, sys
from pathlib import Path
from cultiv import _surface_finish_artifacts as sfa
d = Path(sys.argv[1])
with contextlib.ExitStack() as st:
    for n in sys.argv[2:]:
        st.enter_context(sfa.writer_lock(n, d))
    print('LOCKED', flush=True)
    sys.stdin.readline()
'''


def test_writer_lock(tmp_path):
    """R0 single writer: while an independent process holds the locks, ``write`` / ``write_svg`` /
    ``build_manifest`` raise ``ConcurrentWriter`` and leave the existing bytes unchanged; the locks are released
    on normal exit and on SIGKILL; nested use in one process succeeds; the lock files live outside the
    artifact directory.  Each failed expectation is one mismatch of ``surface_finish_artifact_verify_mismatch_count``."""
    import signal
    import subprocess
    import sys
    probs: list[str] = []
    d = tmp_path / 'surface_finish'
    names = [sfa.CONTRACT_NAME, sfa.svg_name(3), sfa.MANIFEST_NAME]

    def write_all(tag: str) -> None:
        sfa.write(sfa.CONTRACT_NAME, {'tag': tag}, generator='lock_test', directory=d)
        sfa.write_svg(sfa.svg_name(3), f'<svg>{tag}</svg>', directory=d)
        sfa.build_manifest(d, generator='lock_test')

    def snapshot() -> dict:
        return {n: (d / n).read_bytes() for n in names}

    def holder():
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        proc = subprocess.Popen([sys.executable, '-c', _HOLDER, str(d), *names], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        line = proc.stdout.readline().strip()
        if line != b'LOCKED':
            probs.append(f'holder process did not acquire the locks: {line!r}')
        return proc

    def expect_rejected(tag: str) -> None:
        before = snapshot()
        for label, fn in (('write', lambda: sfa.write(sfa.CONTRACT_NAME, {'tag': 'x'}, generator='lock_test', directory=d)),
                          ('write_svg', lambda: sfa.write_svg(sfa.svg_name(3), '<svg>x</svg>', directory=d)),
                          ('build_manifest', lambda: sfa.build_manifest(d, generator='lock_test'))):
            try:
                fn()
                probs.append(f'{tag}: {label} succeeded while another process holds the lock')
            except sfa.ConcurrentWriter:
                pass
        if snapshot() != before:
            probs.append(f'{tag}: bytes changed while the lock was held')

    def expect_writable(tag: str) -> None:
        try:
            write_all(tag)
        except sfa.ConcurrentWriter as ex:
            probs.append(f'{tag}: lock not released: {ex}')

    write_all('initial')
    rep: dict = {'lock_dir': str(sfa.lock_dir(d))}
    # (1) normal exit of the holder
    proc = holder()
    expect_rejected('held')
    proc.stdin.write(b'\n')
    proc.stdin.flush()
    proc.wait(timeout=60)
    expect_writable('after_exit')
    # (2) SIGKILL of the holder
    proc = holder()
    expect_rejected('held_before_kill')
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=60)
    rep['killed_returncode'] = proc.returncode
    expect_writable('after_sigkill')
    # (3) nested use in one process (re-entrant, no self-conflict)
    try:
        with sfa.writer_lock(sfa.CONTRACT_NAME, d):
            with sfa.writer_lock(sfa.CONTRACT_NAME, d):
                sfa.write(sfa.CONTRACT_NAME, {'tag': 'nested'}, generator='lock_test', directory=d)
        with sfa.writer_lock(sfa.MANIFEST_NAME, d):
            sfa.build_manifest(d, generator='lock_test')
    except sfa.ConcurrentWriter as ex:
        probs.append(f'nested lock in one process failed: {ex}')
    # (4) lock files outside the artifact directory; the closed inventory directory holds no lock file
    ld = sfa.lock_dir(d)
    if ld.resolve() == d.resolve() or d.resolve() in ld.resolve().parents:
        probs.append(f'lock directory {ld} inside the artifact directory')
    if any(p.suffix == '.lock' for p in d.iterdir()):
        probs.append('lock file inside the artifact directory')
    if sorted(p.name for p in ld.iterdir()) != sorted(f'{n}.lock' for n in names):
        probs.append(f'unexpected lock files: {sorted(p.name for p in ld.iterdir())}')
    if sfa.lock_dir(sfa.SF_DIR).resolve().parent != sfa.SF_DIR.resolve().parent:
        probs.append('production lock directory is not next to SF_DIR')
    rep['problems'] = probs
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        Path(path).with_name('surface_finish_writer_lock_report.json').write_text(json.dumps(rep, indent=1, default=str) + '\n')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics['surface_finish_artifact_verify_mismatch_count'] = metrics.get('surface_finish_artifact_verify_mismatch_count', 0.0) + len(probs)
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
    assert not probs, probs[:10]
