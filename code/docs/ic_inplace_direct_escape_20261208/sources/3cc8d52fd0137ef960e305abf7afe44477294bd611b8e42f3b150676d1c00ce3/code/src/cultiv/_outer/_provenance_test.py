"""R11 provenance acceptance (part of ``outer_artifact_verify_mismatch_count``): fixtures (i)-(x) with real
snapshot processes (subprocess + spawn workers).

(i)    a worktree file changed after import and before the Store is built: the record carries the snapshot code
       and the snapshot id;
(ii)   a snapshot file changed after import: put refuses; a tampered snapshot fails verification;
(iii)  a worktree-only module cannot be imported in a snapshot process (even with the worktree on sys.path);
(iv)   a worker identity of another snapshot is refused; real spawn workers carry the parent's identity;
(v)    put in the worktree (pytest) process is refused;
(vi)   a cell derived from other inputs is a new record; the old one is kept and superseded;
(vii)  a changed source changes exactly the kinds whose import closure contains it;
(viii) the store has no deletion API;
(ix)   a v2 node does not start while a legacy writer lock of its family is held;
(x)    the v2 store never reads legacy records;
(xi)   changing only snapshot_id / libs / worker identities of a record (payload untouched) is rejected on read;
(xii)  a record stored under another identity's file name is not returned by ``get``;
(xiii) the closed manifest detects an extra record;
(xiv)  the same sources under other library versions are another snapshot, which cannot bootstrap here.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cultiv._outer import _metrics
from cultiv._outer import _provenance as pv
from cultiv._outer import _snapshot
from cultiv._outer import _snapshot_bootstrap as sb

SRC = Path(_snapshot.__file__).resolve().parents[2]
PROBE = "VALUE = 'v1'\n\n\ndef node(store_dir, wt_file):\n    from pathlib import Path\n" \
        "    Path(wt_file).write_text(Path(wt_file).read_text().replace(\"'v1'\", \"'v2'\"))\n" \
        "    from cultiv._outer import _provenance as pv\n    st = pv.V2Store(store_dir)\n" \
        "    env = st.read_path(st.put('probe', {'t': 'i'}, {'value': VALUE}))\n" \
        "    return {'snapshot_id': env['snapshot_id'], 'value': env['payload']['value']}\n"
USER = 'from cultiv._outer import _probe_value\n\n\ndef f():\n    return _probe_value.VALUE\n'


def _worktree(tmp: Path) -> Path:
    wt = tmp / 'wt'
    shutil.copytree(SRC, wt / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (wt / 'src' / 'cultiv' / '_outer' / '_probe_value.py').write_text(PROBE)
    (wt / 'src' / 'cultiv' / '_outer' / '_probe_user.py').write_text(USER)
    for d in ('assets', 'docs', '.outer_locks'):
        (wt / d).mkdir(parents=True, exist_ok=True)
    return wt


def _run(snap: Path, entry: str, args) -> dict:
    cmd, env = sb.launch_command(snap, entry, args)
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, cwd=str(snap))
    line = next((x for x in out.stdout.splitlines() if x.startswith('OUTER_RESULT ')), None)
    return {'rc': out.returncode, 'result': None if line is None else json.loads(line[len('OUTER_RESULT '):]),
            'stderr': out.stderr[-600:]}


def test_provenance(tmp_path):
    rep, probs = {}, []
    wt = _worktree(tmp_path)
    sroot = tmp_path / 'snaps'
    sid, snap = _snapshot.create(wt / 'src', sroot, real_code_root=wt)
    rep['snapshot'] = {'id': sid, 'verify': _snapshot.verify(snap)}
    store = tmp_path / 'outer' / 'v2'

    # (i)
    r = _run(snap, 'cultiv._outer._probe_value:node', {'store_dir': str(store), 'wt_file': str(wt / 'src/cultiv/_outer/_probe_value.py')})
    rep['i'] = r
    ok_i = r['rc'] == 0 and r['result'] == {'snapshot_id': sid, 'value': 'v1'}
    ok_i &= "'v2'" in (wt / 'src/cultiv/_outer/_probe_value.py').read_text()
    sid2, _ = _snapshot.create(wt / 'src', sroot, real_code_root=wt)
    ok_i &= sid2 != sid

    # (ii) tampered after import -> put refused; tampered snapshot -> verification fails
    target = snap / 'src' / 'cultiv' / '_outer' / '_probe_user.py'
    os.chmod(target, 0o644)
    r = _run(snap, 'cultiv._outer._provenance:tamper_after_import_node', {'store_dir': str(store), 'snapshot_file': str(target)})
    rep['ii'] = r
    ok_ii = r['rc'] == 0 and r['result'] and r['result']['refused'] and bool(_snapshot.verify(snap))
    r2 = _run(snap, 'cultiv._outer._provenance:probe_node', {'value': 'after-tamper', 'store_dir': str(store)})
    rep['ii_install'] = {'rc': r2['rc']}
    ok_ii &= r2['rc'] != 0                      # a tampered snapshot does not even bootstrap

    # fresh snapshot for the remaining process fixtures
    sid3, snap3 = _snapshot.create(SRC, sroot, real_code_root=wt)
    # (iii)
    (wt / 'src' / 'cultiv' / '_outer' / '_late_only_in_worktree.py').write_text('X = 1\n')
    r = _run(snap3, 'cultiv._outer._provenance:worktree_import_node',
             {'module': 'cultiv._outer._late_only_in_worktree', 'worktree_src': str(wt / 'src')})
    rep['iii'] = r
    ok_iii = r['rc'] == 0 and r['result']['refused']
    # (iv) forged worker refused; real spawn workers carry the parent's identity
    r = _run(snap3, 'cultiv._outer._provenance:forged_worker_node', {'store_dir': str(store)})
    rw = _run(snap3, 'cultiv._outer._provenance:probe_node', {'value': 'spawn', 'store_dir': str(store), 'workers': 2})
    rep['iv'] = {'forged': r, 'spawn': rw}
    ok_iv = r['rc'] == 0 and r['result']['refused'] and rw['rc'] == 0 and rw['result']['snapshot_id'] == sid3
    if ok_iv:
        env = pv.V2Store.read_path(Path(rw['result']['path']))
        ok_iv = len(env['workers']) == 2 and all(w['sid'] == sid3 and not w['violations'] for w in env['workers']) \
            and all(w['pid'] != os.getpid() for w in env['workers'])
    # (v)
    try:
        pv.V2Store(store).put('probe', {'value': 'in-process'}, {'v': 1})
        ok_v = False
    except pv.ProvenanceError:
        ok_v = True
    # (vi)
    r = _run(snap3, 'cultiv._outer._provenance:supersede_node', {'store_dir': str(tmp_path / 'sup' / 'v2')})
    rep['vi'] = r
    ok_vi = r['rc'] == 0 and r['result']['distinct'] and r['result']['both_kept'] and r['result']['old_superseded'] \
        and r['result']['new_current'] and r['result']['get_new'] == {'corners_present': [True] * 4}
    # (vii) closure fingerprints: only kinds whose closure contains the edited source change
    wt2 = tmp_path / 'wt2'
    shutil.copytree(wt / 'src', wt2 / 'src')
    (wt2 / 'src/cultiv/_outer/_probe_value.py').write_text(PROBE.replace("'v1'", "'v1b'", 1))
    _, sa = _snapshot.create(wt / 'src', tmp_path / 'snaps_a', real_code_root=wt)
    _, sb_ = _snapshot.create(wt2 / 'src', tmp_path / 'snaps_b', real_code_root=wt)
    fp = lambda s, e: _snapshot.kind_fingerprint(s, e)['fingerprint']
    rep['vii'] = {k: [fp(sa, e), fp(sb_, e)] for k, e in (('probe_value', ('cultiv._outer._probe_value',)),
                                                           ('probe_user', ('cultiv._outer._probe_user',)),
                                                           ('cells', ('cultiv._outer._cells',)))}
    ok_vii = (rep['vii']['probe_value'][0] != rep['vii']['probe_value'][1] and rep['vii']['probe_user'][0] != rep['vii']['probe_user'][1]
              and rep['vii']['cells'][0] == rep['vii']['cells'][1])
    # (viii)
    bad = [n for n in dir(pv.V2Store) if any(w in n.lower() for w in ('delete', 'remove', 'prune', 'unlink', 'drop', 'purge'))]
    ok_viii = not bad
    # (ix)
    locks = tmp_path / 'legacy_locks'
    locks.mkdir()
    code = ('import fcntl, sys, time\nf = open(%r, "a+")\nfcntl.flock(f.fileno(), fcntl.LOCK_EX)\nprint("held", flush=True)\n'
            'time.sleep(60)\n') % str(locks / 'dimension_d3.lock')
    proc = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    try:
        pv.guard_legacy('dimension', locks)
        refused = False
    except pv.LegacyBusy:
        refused = True
    proc.kill()
    proc.wait()
    time.sleep(0.2)
    try:
        pv.guard_legacy('dimension', locks)
        released = True
    except pv.LegacyBusy:
        released = False
    ok_ix = refused and released
    # (x) legacy records are never read by the v2 store
    legacy = tmp_path / 'legacy_outer'
    (legacy / 'v2').mkdir(parents=True)
    (legacy / 'cell-0123.json').write_text(json.dumps({'kind': 'cell', 'key': {}, 'source_fingerprint': 'x', 'payload': {},
                                                       'payload_sha256': pv.sha({})}))
    v2 = pv.V2Store(legacy / 'v2', fingerprints={'*': 'f'})
    ok_x = v2.records() == [] and v2.get('cell', {}) is None
    (legacy / 'v2' / 'cell-legacy.json').write_text((legacy / 'cell-0123.json').read_text())
    ok_x &= bool(v2.verify())                     # a legacy envelope inside v2 is rejected, never read as v2

    # (xi) read-side provenance: metadata-only tampering (payload untouched) is rejected; (xii) a record stored under
    # another identity is not returned; (xiii) closed manifest; (xiv) another library environment cannot run
    sup = tmp_path / 'sup' / 'v2'
    clean = pv.V2Store(sup, snapshot_root=sroot).verify(require_manifest=True)
    rep['xi_clean'] = clean
    ok_xi = not clean and ok_iv          # (iv) produced the spawn-worker record tampered below
    for name, field, mutate, expect in (
            ('snapshot_id', 'snapshot_id', lambda e: dict(e, snapshot_id='f' * 64), 'snapshot'),
            ('libs', 'libs', lambda e: dict(e, libs=dict(e['libs'], numpy='0.0.0')), 'libs differ'),
            ('workers', 'workers', lambda e: dict(e, workers=[dict(w, sid='f' * 64) for w in e['workers']]), 'worker')):
        d = tmp_path / f'tamper_{name}'
        src_dir = store if name == 'workers' else sup
        shutil.copytree(src_dir, d)
        f = Path(rw['result']['path']).name if name == 'workers' else sorted(p.name for p in d.glob('cell-*.json'))[0]
        env = json.loads((d / f).read_text())
        (d / f).write_text(json.dumps(mutate(env)))
        got = pv.V2Store(d, snapshot_root=sroot).verify(provenance=True)
        hit = any(expect in x and f in x for x in got)
        rep[f'xi_{name}'] = got[:4]
        ok_xi &= hit
    # (xv) the resume put and the bulk read use the same verification: a record whose metadata only was tampered
    # is refused by a put of the identical payload and by records(); the intact store accepts both
    intact = tmp_path / 'reput_intact'
    shutil.copytree(sup, intact)
    r_ok = _run(snap3, 'cultiv._outer._provenance:reput_node', {'store_dir': str(intact)})
    tampered = tmp_path / 'reput_tampered'
    shutil.copytree(sup, tampered)
    target_cell = sorted(tampered.glob('cell-*.json'))
    for f in target_cell:
        env = json.loads(f.read_text())
        f.write_text(json.dumps(dict(env, libs=dict(env['libs'], numpy='0.0.0'))))
    r_bad = _run(snap3, 'cultiv._outer._provenance:reput_node', {'store_dir': str(tampered)})
    try:
        pv.V2Store(tampered, snapshot_root=sroot, snapshot=snap3).records()
        bulk_refused = False
    except pv.ProvenanceError:
        bulk_refused = True
    bulk_ok = len(pv.V2Store(intact, snapshot_root=sroot, snapshot=snap3).records()) == 2
    rep['xv'] = {'intact': r_ok, 'tampered': r_bad, 'bulk_refused': bulk_refused, 'bulk_ok': bulk_ok}
    ok_xv = (r_ok['rc'] == 0 and not r_ok['result']['refused'] and r_bad['rc'] == 0 and r_bad['result']['refused']
             and bulk_refused and bulk_ok)
    st = pv.V2Store(sup, snapshot_root=sroot, snapshot=snap3)
    names = sorted(p.name for p in sup.glob('cell-*.json'))
    d12 = tmp_path / 'other_identity'
    shutil.copytree(sup, d12)
    want_name = pv.V2Store(d12, snapshot_root=sroot, snapshot=snap3).name(
        pv.V2Store(d12, snapshot=snap3).identity('cell', {'d': 3, 'c': 0}, {'units': 'zzz'}, 'evaluation'))
    shutil.copy(d12 / names[0], d12 / want_name)
    try:
        pv.V2Store(d12, snapshot_root=sroot, snapshot=snap3).get('cell', {'d': 3, 'c': 0}, input_digests={'units': 'zzz'})
        ok_xii = False
    except pv.ProvenanceError:
        ok_xii = True
    ok_xii &= st.get('cell', {'d': 3, 'c': 0}, input_digests={'units': 'b'}) is not None
    d13 = tmp_path / 'extra_record'
    shutil.copytree(sup, d13)
    shutil.copy(d13 / names[0], d13 / ('cell-' + 'e' * 24 + '.json'))
    ok_xiii = any('manifest' in x for x in pv.V2Store(d13, snapshot_root=sroot).verify())
    other_libs = dict(_snapshot.lib_versions(), numpy='0.0.0-other')
    sid_o, snap_o = _snapshot.create(SRC, tmp_path / 'snaps_other', real_code_root=wt, libs_override=other_libs)
    sid_same, _ = _snapshot.create(SRC, tmp_path / 'snaps_other', real_code_root=wt)
    ro = _run(snap_o, 'cultiv._outer._provenance:probe_node', {'value': 'other-env', 'store_dir': str(tmp_path / 'oenv')})
    rep['xiv'] = {'rc': ro['rc'], 'stderr_tail': ro['stderr'][-200:]}
    ok_xiv = ro['rc'] != 0 and 'execution environment differs' in ro['stderr'] and sid_o != sid_same
    rows = {'i_snapshot_code_and_id': ok_i, 'ii_tamper_refused': ok_ii, 'iii_worktree_module_refused': ok_iii,
            'iv_worker_identity': ok_iv, 'v_in_process_put_refused': ok_v, 'vi_supersede': ok_vi,
            'vii_closure_fingerprints': ok_vii, 'viii_no_delete_api': ok_viii, 'ix_legacy_lock_blocks': ok_ix,
            'x_legacy_not_read': ok_x, 'xi_metadata_tamper_rejected': ok_xi, 'xii_other_identity_not_returned': ok_xii,
            'xiii_closed_manifest': ok_xiii, 'xiv_other_environment_refused': ok_xiv,
            'xv_resume_put_and_bulk_read_verify': ok_xv}
    rep['rows'] = rows
    probs += [f'provenance fixture {k} failed' for k, v in rows.items() if not v]
    probs += [f'snapshot: {x}' for x in rep['snapshot']['verify']]
    _metrics.record('outer_artifact_verify_mismatch_count', 'provenance', probs, rep)


def test_real_snapshot_verifies(tmp_path):
    """The real code/src snapshot is content-addressed and reproducible (same bytes -> same id)."""
    a, pa = _snapshot.create(SRC, tmp_path / 's1')
    b, pb = _snapshot.create(SRC, tmp_path / 's2')
    probs = [] if a == b else ['the same sources gave two snapshot ids']
    probs += _snapshot.verify(pa)
    man = _snapshot.read_manifest(pa)
    probs += [f'test file in the snapshot: {r}' for r in man['files'] if _snapshot.is_test(r)]
    if 'cultiv/_outer/_run_test.py' not in man['files']:
        probs.append('generator file missing from the snapshot')
    _metrics.record('outer_artifact_verify_mismatch_count', 'snapshot_real', probs, {'id': a, 'n_files': len(man['files'])})
