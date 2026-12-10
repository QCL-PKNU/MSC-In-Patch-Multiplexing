"""Negative/positive tests of the Phase-I artifact contract (plan R16) on temporary copies.

The real artifact directory is only read (its full verification, including
solution and witness re-checks, is part of ``_inset_tip_interface_test.py``
and contributes to ``tip_interface_search_selfcheck_mismatch_count``).  Every
mutation below happens in a ``tmp_path`` copy.
"""

import gzip
import json
import shutil
from pathlib import Path

import pytest

from cultiv import _phase1_artifacts as art


def _copy(tmp_path: Path, name: str) -> Path:
    assert (art.PHASE1_DIR / art.MANIFEST_NAME).exists(), 'generate the Phase-I artifacts first (steps 2 and 4)'
    dst = tmp_path / name
    shutil.copytree(art.PHASE1_DIR, dst)
    return dst


def _rewrite(path: Path, mutate) -> None:
    payload = art.read_artifact(path)
    mutate(payload)
    raw = art.dumps(payload).encode()
    if path.name.endswith('.gz'):
        raw = gzip.compress(raw, mtime=0)
    path.write_bytes(raw)


def _verify(directory: Path) -> art.VerifyReport:
    return art.verify(directory, check_solutions=False, check_witnesses=False)


def test_positive_copy_verifies(tmp_path):
    d = _copy(tmp_path, 'ok')
    report = _verify(d)
    assert report.ok, report.problems
    assert report.details['required'][0] == art.GEOMETRY_ARTIFACT
    assert art.STATUS_LINES == {'original_inward_d15_objective': 'INCOMPLETE', 'inset15_production': 'not_started'}


def test_altered_file_without_manifest_update_is_rejected(tmp_path):
    d = _copy(tmp_path, 'altered')
    name = art.witness_artifact_name(art.WITNESS_CODES[0])
    _rewrite(d / name, lambda p: p['data'].__setitem__('note', 'tampered'))
    report = _verify(d)
    assert not report.ok and any('sha256 differs' in p for p in report.problems), report.problems


def test_changed_inputs_are_rejected(tmp_path):
    d = _copy(tmp_path, 'inputs')
    name = art.search_artifact_name(art.INSTANCE_LABELS[0])
    _rewrite(d / name, lambda p: p['inputs']['limits'].__setitem__('max_nodes', 1))
    art.build_manifest(d)
    report = _verify(d)
    assert not report.ok and any('inputs differ' in p for p in report.problems), report.problems


def test_changed_fingerprint_is_rejected(tmp_path):
    d = _copy(tmp_path, 'fingerprint')
    name = art.witness_artifact_name(art.WITNESS_CODES[1])
    _rewrite(d / name, lambda p: p['source_fingerprint'].__setitem__('combined', '0' * 64))
    art.build_manifest(d)
    report = _verify(d)
    assert not report.ok and any('fingerprint differs' in p for p in report.problems), report.problems
    # a single changed file hash is also detected even if the combined hash were kept
    d2 = _copy(tmp_path, 'fingerprint2')
    _rewrite(d2 / name, lambda p: p['source_fingerprint']['files'].__setitem__(art.FINGERPRINT_FILES[0], '1' * 64))
    art.build_manifest(d2)
    report2 = _verify(d2)
    assert not report2.ok and any('fingerprint of' in p for p in report2.problems), report2.problems


def test_deleted_required_file_is_rejected(tmp_path):
    d = _copy(tmp_path, 'deleted')
    (d / art.witness_artifact_name(art.WITNESS_CODES[2])).unlink()
    report = _verify(d)
    assert not report.ok and any('missing' in p for p in report.problems), report.problems
    d2 = _copy(tmp_path, 'deleted-search')
    (d2 / art.search_artifact_name(art.INSTANCE_LABELS[1])).unlink()
    report2 = _verify(d2)
    assert not report2.ok, report2.problems


def test_error_status_is_rejected(tmp_path):
    d = _copy(tmp_path, 'error')
    name = art.search_artifact_name(art.INSTANCE_LABELS[2])
    _rewrite(d / name, lambda p: p.__setitem__('status', 'error'))
    art.build_manifest(d)
    report = _verify(d)
    assert not report.ok and any('!= completed' in p for p in report.problems), report.problems


def test_missing_witness_basis_is_rejected_and_unknown_is_accepted(tmp_path):
    d = _copy(tmp_path, 'witness-missing')
    name = art.witness_artifact_name(art.WITNESS_CODES[3])
    _rewrite(d / name, lambda p: p['data']['witness'].pop('Z'))
    art.build_manifest(d)
    report = _verify(d)
    assert not report.ok and any('basis Z missing' in p for p in report.problems), report.problems

    d2 = _copy(tmp_path, 'witness-unknown')

    def to_unknown(p):
        p['data']['witness']['X'] = {'basis': 'X', 'status': 'unknown_within_limits', 'weight': None, 'pauli_xy': None,
                                     'message': 'synthetic: no undetectable error within the search limits',
                                     'inputs': p['data']['witness']['X']['inputs']}
    _rewrite(d2 / name, to_unknown)
    art.build_manifest(d2)
    report2 = art.verify(d2, check_solutions=False, check_witnesses=True)
    assert report2.ok, report2.problems

    d3 = _copy(tmp_path, 'witness-error-status')
    _rewrite(d3 / name, lambda p: p['data']['witness']['X'].__setitem__('status', 'error'))
    art.build_manifest(d3)
    report3 = _verify(d3)
    assert not report3.ok and any("witness X status 'error'" in p for p in report3.problems), report3.problems


def test_not_run_and_error_search_statuses_are_both_rejected_but_distinguished(tmp_path):
    """F35: a serialisable ``not_run`` (never attempted) is not a completed investigation; it is
    rejected by the final verification with a message distinct from a tool ``error``."""
    d = _copy(tmp_path, 'not-run')
    name = art.search_artifact_name(art.INSTANCE_LABELS[0])

    def to_not_run(p):
        s = p['data']['search']
        s['status'] = 'not_run'
        s['termination_reason'] = 'synthetic'
        s['solutions'] = []
        s['solutions_found'] = 0
    _rewrite(d / name, to_not_run)
    art.build_manifest(d)
    report = art.verify(d, check_solutions=True, check_witnesses=False)
    assert not report.ok and any("search not completed: status 'not_run'" in p for p in report.problems), report.problems
    assert not any("status 'error'" in p for p in report.problems)
    # the format-level check alone (no solution re-check) also rejects it
    report_fmt = _verify(d)
    assert not report_fmt.ok and any("search not completed: status 'not_run'" in p for p in report_fmt.problems)

    d2 = _copy(tmp_path, 'search-error')

    def to_error(p):
        s = p['data']['search']
        s['status'] = 'error'
        s['solutions'] = []
        s['solutions_found'] = 0
    _rewrite(d2 / name, to_error)
    art.build_manifest(d2)
    report = art.verify(d2, check_solutions=True, check_witnesses=False)
    assert not report.ok and any("search not completed: status 'error'" in p for p in report.problems), report.problems

    # an inconsistent "completed" record (candidate_limit without reaching the cap) is rejected too
    d3 = _copy(tmp_path, 'inconsistent-limit')

    def to_inconsistent(p):
        p['data']['search']['complete_evaluated'] = 1
    _rewrite(d3 / name, to_inconsistent)
    art.build_manifest(d3)
    report3 = art.verify(d3, check_solutions=True, check_witnesses=False)
    assert not report3.ok and any('candidate_limit inconsistent' in p for p in report3.problems), report3.problems


def test_extra_file_and_missing_manifest_are_rejected(tmp_path):
    d = _copy(tmp_path, 'extra')
    (d / 'stray.json').write_text('{}')
    report = _verify(d)
    assert not report.ok and any('unexpected files' in p for p in report.problems), report.problems
    d2 = _copy(tmp_path, 'no-manifest')
    (d2 / art.MANIFEST_NAME).unlink()
    report2 = _verify(d2)
    assert not report2.ok and 'manifest missing' in report2.problems[0]


def test_write_artifact_is_atomic_and_fails_closed(tmp_path):
    target = tmp_path / 'x.json.gz'
    with pytest.raises(TypeError):
        art.write_artifact(target, {'data': {1, 2, object()}})
    assert not target.exists() and not list(tmp_path.iterdir())
    sha = art.write_artifact(target, {'a': 1})
    assert target.exists() and art.read_artifact(target) == {'a': 1} and sha == art.sha256_file(target)
    assert not [p for p in tmp_path.iterdir() if '.tmp-' in p.name]
