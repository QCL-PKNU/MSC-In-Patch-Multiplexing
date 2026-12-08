"""R11 / R12 acceptance.

* ``outer_artifact_verify_mismatch_count``: durability fixtures (resume identical, corruption rejected,
  concurrent writer rejected, lock released after SIGKILL, same-fingerprint overwrite rejected, stale record
  never read as current), forgeries of the real store rejected on a copy, the real store verifies.
* ``outer_status_derivation_mismatch_count``: the status is re-derived from the records; forgeries hiding a
  failed policy / Phi / record-contract / IF-3 instrument stage or C_full are rejected.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time

from cultiv._outer import _artifacts
from cultiv._outer import _metrics
from cultiv._outer import _store


def _durability(tmp_path) -> dict:
    out = {}
    s = _store.Store(tmp_path / 'a', fingerprint='f1')
    p = s.put('cell', {'d': 3, 'c': 0}, {'x': 1})
    before = p.read_bytes()
    s.put('cell', {'d': 3, 'c': 0}, {'x': 1})
    out['resume_identical'] = p.read_bytes() == before
    try:
        s.put('cell', {'d': 3, 'c': 0}, {'x': 2})
        out['same_fingerprint_overwrite_rejected'] = False
    except _store.RecordConflict:
        out['same_fingerprint_overwrite_rejected'] = True
    s2 = _store.Store(tmp_path / 'a', fingerprint='f2')
    out['stale_not_current'] = s2.get('cell', {'d': 3, 'c': 0}) is None and bool(s2.verify())
    data = json.loads(p.read_text())
    data['payload']['x'] = 5
    p.write_text(json.dumps(data))
    out['corruption_rejected'] = any('digest' in x for x in s.verify())
    lockdir = tmp_path / 'locks'
    with _store.writer_lock('w', lockdir):
        try:
            with _store.writer_lock('w', lockdir):
                out['concurrent_writer_rejected'] = False
        except _store.LockHeld:
            out['concurrent_writer_rejected'] = True
    code = ('import sys,time; sys.path.insert(0, %r)\nfrom cultiv._outer import _store\n'
            'with _store.writer_lock("k", %r):\n    print("held", flush=True)\n    time.sleep(60)\n') % (
        str(_store.CODE_ROOT / 'src'), str(lockdir))
    proc = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    try:
        with _store.writer_lock('k', lockdir):
            held_rejected = False
    except _store.LockHeld:
        held_rejected = True
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    try:
        with _store.writer_lock('k', lockdir):
            released = True
    except _store.LockHeld:
        released = False
    out['sigkill_releases_lock'] = held_rejected and released
    s3 = _store.Store(tmp_path / 'b', fingerprint='f1')
    s3.put('cell', {'d': 5, 'c': 1}, {'y': 1})
    s3.write_manifest()
    (tmp_path / 'b' / 'extra.json').write_text('{}')
    out['extra_file_rejected'] = bool(s3.verify())
    # generator nodes resume: running the same node twice leaves the record byte-identical (no RecordConflict)
    from cultiv._outer import _nodes
    s4 = _store.Store(tmp_path / 'c')
    _nodes.audit_node(s4)
    _nodes.injection_fixtures_node(s4)
    before = {p.name: p.read_bytes() for p in (tmp_path / 'c').glob('*.json')}
    try:
        _nodes.audit_node(s4)
        _nodes.injection_fixtures_node(s4)
        out['node_rerun_resumes_identically'] = before == {p.name: p.read_bytes() for p in (tmp_path / 'c').glob('*.json')}
    except _store.RecordConflict:
        out['node_rerun_resumes_identically'] = False
    # the generator file is part of the provenance: a record of other generator bytes is never current
    fp = _store.source_fingerprint()
    out['generator_in_fingerprint'] = 'cultiv/_outer/_run_test.py' in fp['files'] and 'docs/outer/phi_lemma.md' in fp['files']
    files = dict(fp['files'], **{'cultiv/_outer/_run_test.py': '0' * 64})
    s5 = _store.Store(tmp_path / 'c', fingerprint=_store.sha(files))
    out['changed_generator_not_current'] = s5.get('audit', {'items': ['A1', 'A2', 'A3', 'A4', 'A5']}) is None
    return out


def test_artifacts(tmp_path):
    probs, rep = [], {}
    dur = _durability(tmp_path)
    rep['durability'] = dur
    probs += [f'durability fixture {k} failed' for k, v in dur.items() if not v]
    # stage B: closed inventory {v2/, legacy/}; the v2 store verifies (envelopes, names, snapshot provenance,
    # manifest); the legacy archive matches its index; nothing else at the top of outer/
    from cultiv._outer import ARTIFACT_DIR
    from cultiv._outer import _legacy
    from cultiv._outer import _provenance as pv
    from cultiv._outer import _snapshot
    extra = sorted(p.name for p in ARTIFACT_DIR.iterdir() if p.name not in ('v2', 'legacy')) if ARTIFACT_DIR.exists() else []
    probs += [f'outer/{x}: outside the closed inventory (v2/, legacy/)' for x in extra]
    probs += [f'legacy archive: {x}' for x in _legacy.verify()]
    real = pv.V2Store(snapshot_root=_snapshot.default_root())
    vp = real.verify(require_manifest=True)
    rep['real_store_problems'] = vp[:20]
    probs += [f'v2 store: {x}' for x in vp]
    recs = sorted(p for p in real.dir.glob('*.json') if p.name != pv.MANIFEST) if real.dir.exists() else []
    if recs:
        dst = tmp_path / 'forged'
        shutil.copytree(real.dir, dst)
        f = dst / recs[0].name
        env = json.loads(f.read_text())
        env['payload'] = {'forged': True}
        f.write_text(json.dumps(env))
        rep['forged_payload_rejected'] = bool(pv.V2Store(dst, snapshot_root=_snapshot.default_root()).verify())
        # payload forged AND re-hashed: the digest matches, the record name / provenance still verify -> only the
        # acceptance re-derivations catch it; here the closed manifest must
        env['payload_sha256'] = pv.sha(env['payload'])
        f.write_text(json.dumps(env))
        # (without a manifest the store is already counted above as 'manifest missing')
        rep['rehashed_forgery_rejected_by_manifest'] = (not (real.dir / pv.MANIFEST).exists()) or any(
            'manifest' in x for x in pv.V2Store(dst, snapshot_root=_snapshot.default_root()).verify())
        shutil.copytree(real.dir, tmp_path / 'copy0')
        rep['unforged_copy_verifies'] = not pv.V2Store(tmp_path / 'copy0', snapshot_root=_snapshot.default_root()).verify()
        if not rep['unforged_copy_verifies'] and not vp:
            probs.append('an unmodified copy of the v2 store does not verify')
        for k in ('forged_payload_rejected', 'rehashed_forgery_rejected_by_manifest'):
            if not rep[k]:
                probs.append(f'v2 store forgery not rejected ({k})')
    _metrics.record('outer_artifact_verify_mismatch_count', 'artifacts', probs, rep)


def test_status():
    probs, rep = [], {}
    derived = _artifacts.status()
    rep['status'] = derived
    if derived['full_goal_complete'] and 'unresolved' in derived['C_full']:
        probs.append('full_goal_complete true while C_full is unresolved')
    probs += _artifacts.status_problems(json.loads(json.dumps(derived)), derived)
    forg = {}
    # plan-16: every four-sided stage line hidden as complete, and C_full hidden, must be rejected
    hides = [(f'hide_{line}', (lambda line: lambda s: s['stage_status'].__setitem__(line, {'status': 'complete'}))(line))
             for line, *_ in _artifacts.FOUR_STAGES]
    for name, mutate in hides + [
            ('hide_c_full', lambda s: (s.__setitem__('full_goal_complete', True), s.__setitem__('blockers', [])))]:
        s = json.loads(json.dumps(derived))
        mutate(s)
        changed = s != json.loads(json.dumps(derived))
        forg[name] = (not changed) or bool(_artifacts.status_problems(s, derived))
    rep['forgeries_rejected'] = forg
    probs += [f'status forgery {k} not rejected' for k, v in forg.items() if not v]
    st = _store.current()
    stored = [p for _, p in _store.payloads(st, 'status')]
    for p in stored:
        probs += [f'stored status: {x}' for x in _artifacts.status_problems(p, derived)]
    rep['n_stored_status'] = len(stored)
    if derived.get('scope') != 'plan-16 four-sided':
        probs.append('status is not derived from the four-sided lines')
    _metrics.record('outer_status_derivation_mismatch_count', 'status', probs, rep)


def test_four_store_fixtures(tmp_path):
    """plan-16 R11 fixtures (xi)-(xv)."""
    from cultiv._outer import _provenance as pv
    rows, rep = {}, {}
    # (xi) a four-sided path refuses a historical record
    hist = _store.HistoricalRecord({'ok': True})
    hist['historical'] = True
    try:
        _store.require_four_evidence(hist)
        rows['xi_four_refuses_historical'] = False
    except _store.HistoricalRefused:
        rows['xi_four_refuses_historical'] = True
    rows['xi_four_refuses_historical'] &= _store.require_four_evidence({'ok': True}) == {'ok': True}
    # (xii) an upstream four_patch record superseded (other footprint / sources): the downstream interface record
    # that names the old one is no longer current
    env = lambda kind, key, fp, inputs, payload: {'kind': kind, 'key': key, 'kind_fp': fp, 'input_digests': dict(inputs),
                                                  'chain_ref': 'evaluation', 'snapshot_id': 's', 'libs': {}, 'workers': [],
                                                  'payload': payload, 'payload_sha256': pv.sha(payload)}
    pkey = {'d': 3, 'c': 0, 'footprint': 'F1'}
    old = env('four_patch', pkey, 'old', {}, {'v': 1})
    new = env('four_patch', pkey, 'cur', {}, {'v': 2})
    down = env('four_interface', {'d': 3, 'c': 0, 'side': 'N'}, 'cur', {'four_patch': pv.V2Store.digest(old)}, {'v': 3})
    cur, _ = pv.resolved_records([old, new, down], lambda kind: 'cur')
    rows['xii_downstream_of_superseded_not_current'] = pv.V2Store.digest(down) not in cur and pv.V2Store.digest(new) in cur
    # (xiii) resuming never duplicates a record: covered by the real snapshot fixture (_provenance_test xv: identical
    # put is a no-op, tampered metadata refused); here the identity of the same payload is the same file name
    st = pv.V2Store(tmp_path / 'v2', fingerprints={'*': 'f'})
    ident = st.identity('four_patch', pkey, {}, 'evaluation')
    rows['xiii_same_identity_same_name'] = st.name(ident) == st.name(st.identity('four_patch', dict(pkey), {}, 'evaluation'))
    # (xiv) an unregistered kind is refused before anything is written
    try:
        st.put('four_unregistered', {'d': 3}, {'v': 1})
        rows['xiv_unregistered_kind_refused'] = False
    except pv.UnregisteredKind:
        rows['xiv_unregistered_kind_refused'] = not (tmp_path / 'v2').exists()
    # (xv) top-only kinds: hidden from the current view, readable only through the historical reader (verified,
    # marked historical); the historical reader refuses four kinds
    view = _store.current()
    hist_conn = _store.get_historical('connection')
    rows['xv_top_only_hidden_from_current'] = view.get('connection', {'d': 3, 'c': 0, 'attempts': 0}) is None \
        and not view.payloads('connection')
    rows['xv_historical_reader_marks'] = bool(hist_conn) and all(r.get('historical') is True for r in hist_conn)
    try:
        _store.get_historical('four_patch')
        rows['xv_historical_reader_refuses_four_kind'] = False
    except _store.HistoricalRefused:
        rows['xv_historical_reader_refuses_four_kind'] = True
    rep['rows'] = rows
    rep['n_historical_connection'] = len(hist_conn)
    probs = [f'four store fixture {k} failed' for k, v in rows.items() if not v]
    _metrics.record('outer_artifact_verify_mismatch_count', 'four_store_fixtures', probs, rep)
