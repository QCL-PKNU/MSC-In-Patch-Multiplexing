"""Acceptance of the internal IC statistical follow-up (plan-04 Q0-Q11; 10 metrics, each asserted exactly 0).

Metric metadata shots=102400, seed=0 means 102400 shots per stream per seed with seeds 0..2 (a convention of the
validation adapter); the metric values are counts of mismatches, not Monte Carlo estimates.

* ``ic_stats_restoration_byte_mismatch_count``: 47 = 8 + 39 restored files byte-identical to file_map / outer record.
* ``ic_stats_precondition_mismatch_count``: per (d, p) C0 open (48 rows), masks, splitter, C1, C2, end-MPP absence,
  production-path equality, stream / harness / certified-baseline fingerprints equal the stored ones.
* ``ic_stats_harness_fixture_mismatch_count``: hand values (Fisher 17/35, delta / SE / phi, Holm, Wilson, D, MDE),
  degeneracy and toy circuits shot by shot.
* ``ic_stats_preregistration_mismatch_count``: pre-registration hash code == file == manifests == aggregate, m = 72,
  alpha change rejected, exact enumeration E1-E4 and the Monte Carlo randomisation tolerance.
* ``ic_stats_negative_control_miss_count``: R1-R4 record-mapping controls and the other controls on real functions.
* ``ic_stats_raw_batch_integrity_mismatch_count``: 900 batches, keys, digests, replay and the independent path.
* ``ic_stats_shot_total_mismatch_count``, ``ic_stats_zero_noise_control_mismatch_count``,
  ``ic_stats_cost_ledger_mismatch_count``, ``ic_stats_reaggregation_mismatch_count``.
"""

import dataclasses
import json
import math
import os
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np

from cultiv import _ic_internal_stats as st

METRIC_SHOTS = 102400
METRIC_SEED = 0
_PARTS: dict = {}


def _record(metric: str, part: str, problems: list, report: dict) -> None:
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
        p.with_name(f'ic_stats_{part}_report.json').write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def _registered() -> bool:
    return st.STORE.path('preregistration.json').exists()


def test_restoration():
    probs = st.restoration_mismatches()
    inv = st.restoration_inventory()
    if (inv['n_files'], inv['n_internal'], inv['n_outer']) != (47, 8, 39):
        probs.append(f'inventory counts {(inv["n_files"], inv["n_internal"], inv["n_outer"])}')
    _record('ic_stats_restoration_byte_mismatch_count', 'restoration', probs,
            {'counts': [inv['n_files'], inv['n_internal'], inv['n_outer']], 'source_commit': inv['source_commit']})


# ── hand fixtures ─────────────────────────────────────────────────────────

def _close(a, b, tol=1e-12) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def test_harness_fixtures():
    probs, rep = [], {}
    z = st.Z95
    if st.fisher_exact_fraction([[3, 1], [1, 3]]) != Fraction(17, 35):
        probs.append('exact Fisher [[3,1],[1,3]] != 17/35')
    if not _close(st.fisher_p([[3, 1], [1, 3]]), 17 / 35):
        probs.append(f'scipy Fisher {st.fisher_p([[3, 1], [1, 3]])} != 17/35')
    O = [0] * 16
    O[3], O[1], O[2], O[0] = 40, 10, 10, 40               # IC0 x IC1: n11 = 40, n10 = 10, n01 = 10, n00 = 40
    ps = st.pair_stats(O, 0, 1)
    rep['pair'] = {k: ps[k] for k in ('delta', 'se', 'phi')}
    if not (_close(ps['delta'], 0.15) and _close(ps['se'], 0.02) and _close(ps['phi'], 0.6)):
        probs.append(f'(40,10,10,40): delta/SE/phi {rep["pair"]} != 0.15 / 0.02 / 0.6')
    if not all(_close(a, b) for a, b in zip(st.holm([0.001, 0.004, 0.03, 0.5]), [0.004, 0.012, 0.06, 0.5])):
        probs.append(f'Holm {st.holm([0.001, 0.004, 0.03, 0.5])}')
    w = st.wilson(0, 10)
    if not (w[0] == 0.0 and _close(w[1], z * z / (10 + z * z))):
        probs.append(f'Wilson x=0 n=10 {w}')
    half = z * math.sqrt(0.025 + z * z / 400) / (1 + z * z / 10)
    nc = st.newcombe(5, 10, 5, 10)
    if not (_close(nc[0], -math.sqrt(2) * half) and _close(nc[1], math.sqrt(2) * half)):
        probs.append(f'Newcombe (5/10 - 5/10) {nc}')
    E1 = st.table_from_rows(['1111', '1111', '0000', '0000'])
    dp = st.dp_stats(E1)
    if not (_close(dp['value'], -7 / 16) and _close(dp['se'], 0.125)):
        probs.append(f'D^P fixture {dp}')
    ds = st.ds_stats(2, 4, [2, 2, 2, 2], [4, 4, 4, 4])
    if not (_close(ds['value'], -7 / 16) and _close(ds['se'], math.sqrt(0.0625 + 4 * (1 / 64) * 0.0625))):
        probs.append(f'D^S fixture {ds}')
    from scipy.stats import norm
    k = norm.ppf(1 - 0.01 / 144) + norm.ppf(0.8)
    if not (_close(st.mde_Delta(0.5, 100, 100), k * math.sqrt(0.25 * 0.02), 1e-9) and _close(st.mde_delta_ij(0.5, 0.5, 100), k * 0.025, 1e-9)):
        probs.append('MDE closed form')
    m = st.passing_ic_stats(E1)
    if not (_close(m['mean'], 2.0) and _close(m['se'], 1.0)):
        probs.append(f'passing-IC mean / SE {m}')
    # degeneracy: pi_i = 1 -> phi, SE interval and MDE undefined; all-fail -> a = 0
    Odeg = [0] * 16
    Odeg[1], Odeg[3] = 6, 4
    pd = st.pair_stats(Odeg, 0, 1)
    if pd['phi'] is not None or pd['wald'] is not None or pd['se'] != 0 or pd['mde'] is not None:
        probs.append(f'degenerate pair {pd}')
    if st.mde_Delta(1.0, 10, 10) is not None:
        probs.append('MDE defined at pi = 1')
    # toy circuits through the real harness, shot by shot
    before = dict(st.SHOT_LEDGER)
    toy = st.Stream('toy', list(st.stim.Circuit(st.RECORD_FIXTURE).flattened()), 3)
    cfg = {'masks': [[0], [1]], 'meas_positions': [[0], [1, 2]], 'postselection': st.POSTSELECTION}
    with st.shot_category('verification:toy_circuits'):
        r = st.run_stream(toy, cfg, 64, st.stim_seed((st.NS_FIXTURE, st.FX_TOY, 0)))
    pat = st.encode('packed', r['pass'])
    if not ((pat == 1).all() and (st.decode('packed', pat, 64)[:2] == r['pass']).all()):
        probs.append('deterministic toy: pattern != 0b0001 or decode mismatch')
    toy2 = st.Stream('toy2', list(st.stim.Circuit('R 0 1\nTICK\nX_ERROR(0.3) 0\nX_ERROR(0.6) 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]').flattened()), 2)
    cfg2 = {'masks': [[0], [1]], 'meas_positions': [[0], [1]], 'postselection': st.POSTSELECTION}
    with st.shot_category('verification:toy_circuits'):
        r2 = st.run_stream(toy2, cfg2, 1024, st.stim_seed((st.NS_FIXTURE, st.FX_TOY, 1)), keep_measurements=True)
    ind = st.independent_check(r2, dict(cfg2, A=[[0], [1]]))
    if not ((r2['pass'] == ~r2['meas']).all() and ind['detector_mismatch_shots'] == 0 and ind['pass_mismatch_shots'] == 0):
        probs.append('random toy: pass bits differ from the measurement flips shot by shot')
    pat2 = st.encode('packed', r2['pass'])
    if not (pat2 == r2['pass'][0].astype(np.uint8) + 2 * r2['pass'][1].astype(np.uint8)).all():
        probs.append('pattern encoding')
    one = st.encode('single0', r2['pass'][:1])
    if not (st.decode('single0', one, 1024) == r2['pass'][:1]).all():
        probs.append('single encoding round trip')
    rep['toy_pass_counts'] = [int(x) for x in r2['pass'].sum(axis=1)]
    rep['circuit_shots'] = st.ledger_delta(before)
    if rep['circuit_shots'] != {'verification:toy_circuits': 64 + 1024}:
        probs.append(f'shot ledger {rep["circuit_shots"]} != toy circuits 1088')
    _record('ic_stats_harness_fixture_mismatch_count', 'fixtures', probs, rep)


ENUMERATION = {
    'E1': (['1111', '1111', '0000', '0000'], Fraction(1, 27), Fraction(1, 216), 216, {'X2': False, 'D_P': False}),
    'E2': (['0000', '0000', '0111', '0111'], Fraction(1, 9), Fraction(1, 36), 36, {'X2': False, 'D_P': False}),
    'E3': (['1000', '1000', '1111', '1111'], Fraction(1, 9), Fraction(1), 36, {'X2': False, 'D_P': True}),
    'E4': (['1010', '1010', '1010'], Fraction(1), Fraction(1), 1, {'X2': True, 'D_P': True}),
}


def test_randomization_enumeration():
    probs, rep = [], {}
    for name, (rows, px2, pdp, n_arr, const) in ENUMERATION.items():
        e = st.exact_randomization(st.table_from_rows(rows))
        rep[name] = {'p_X2': str(e['p_X2']), 'p_D_P': str(e['p_D_P']), 'arrangements': e['arrangements'], 'constant': e['conditional_constant']}
        if (e['p_X2'], e['p_D_P'], e['arrangements'], e['conditional_constant']) != (px2, pdp, n_arr, const):
            probs.append(f'{name}: {rep[name]} != {px2}, {pdp}, {n_arr}, {const}')
    # E2 companion table B: same marginals, different statistics (non-constant conditional law)
    A_, B_ = st.table_from_rows(['0000', '0000', '0111', '0111']), st.table_from_rows(['0000', '0011', '0101', '0110'])
    if st.column_sums(A_) != st.column_sums(B_):
        probs.append('E2 tables A / B marginals differ')
    if not (_close(st.x2_value(A_), 12) and _close(st.x2_value(B_), 4) and _close(st.dp_stats(A_)['value'], -3 / 8)
            and _close(st.dp_stats(B_)['value'], -1 / 8)):
        probs.append('E2 tables A / B: X2 12 / 4, D^P -3/8 / -1/8')
    # Monte Carlo conditional randomisation (namespace 3, B = 99999) against the exact values
    B = st.B_RANDOMIZATION
    for name, fx in (('E1', st.FX_MC_E1), ('E2', st.FX_MC_E2)):
        rows, px2, pdp = ENUMERATION[name][:3]
        mc = st.randomization_test(st.table_from_rows(rows), B, st.rng_for((st.NS_FIXTURE, fx)))
        rep[f'{name}_mc'] = {'p_X2': mc['p_X2'], 'p_D_P': mc['p_D_P']}
        for got, want in ((mc['p_X2'], float(px2)), (mc['p_D_P'], float(pdp))):
            if abs(got - want) > 5 * math.sqrt(want * (1 - want) / B) + 1 / (B + 1):
                probs.append(f'{name} MC p {got} vs exact {want}')
    _record('ic_stats_preregistration_mismatch_count', 'enumeration', probs, rep)


def test_preregistration(tmp_path):
    probs, rep = [], {}
    if st.PREREGISTRATION['tests']['family_size'] != 72 or st.STORE.family_size != 72:
        probs.append('family size != 72')
    probs += st.verify_preregistration_file(st.STORE)
    if _registered():
        doc = json.loads(st.STORE.path('preregistration.json').read_text())
        rep['sha256'] = doc.get('sha256')
        man_bad = 0
        for gid, path in st.scan_generations(st.STORE).items():
            for m in path.glob('*/b*.json'):
                man = json.loads(m.read_text())
                if man['prereg_sha256'] != st.preregistration_sha() or man['generated_at'] < doc['registered_at']:
                    man_bad += 1
        if man_bad:
            probs.append(f'{man_bad} manifests with another pre-registration hash or generated before registration')
        agg_path = st.STORE.path('aggregate.json')
        if agg_path.exists():
            agg = json.loads(agg_path.read_text())
            if agg['preregistration_sha256'] != st.preregistration_sha() or agg['family_size'] != 72 or agg['alpha'] != st.ALPHA:
                probs.append('aggregate pre-registration hash / family size / alpha')
        else:
            probs.append('aggregate.json missing')
        # alpha change on a copy is rejected (verification and generation)
        tiny = st.tiny_store(tmp_path / 'alpha')
        st.clone_registration(st.STORE, tiny)
        bad = json.loads(tiny.path('preregistration.json').read_text())
        bad['preregistration']['tests']['alpha'] = 0.05
        bad['sha256'] = st.digest(bad['preregistration'])
        tiny.path('preregistration.json').write_text(st.dumps(bad))
        rej = bool(st.verify_preregistration_file(tiny))
        gen_rej = False
        try:
            st.generate(tiny, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
        except (st.RegistrationError, st.ProvenanceError):
            gen_rej = True
        reg_rej = False
        try:
            st.register(tiny)
        except st.RegistrationError:
            reg_rej = True
        rep['alpha_change_rejected'] = [rej, gen_rej, reg_rej]
        if not (rej and gen_rej and reg_rej):
            probs.append(f'alpha change not rejected {rep["alpha_change_rejected"]}')
    _record('ic_stats_preregistration_mismatch_count', 'prereg', probs, rep)


# ── preconditions and costs ───────────────────────────────────────────────

def test_preconditions():
    probs, rep = [], {}
    before = dict(st.SHOT_LEDGER)
    n_rows = 0
    for d in st.DCOLORS:
        for pi in range(len(st.NOISES)):
            pc = st.preconditions(d, pi)
            probs += pc['problems']
            n_rows += sum(1 for v in pc['rows'].values() if v['ok'])
            rep[f'd{d}/p{pi}'] = {'C1': pc['C1'], 'C2': pc['C2'], 'end_mpp': pc['end_mpp'], 'production_path': pc['production_path'],
                                  'spectator_ledger': pc['spectator_ledger'], 'masks': pc['masks'],
                                  'streams': {k: v['sha256'] for k, v in pc['streams'].items()}}
    if n_rows != 48:
        probs.append(f'{n_rows} C0 open rows ok != 48')
    if _registered():
        for d in st.DCOLORS:
            fresh = st.fingerprint_payload(d)
            fp = st.load_fingerprints(st.STORE, d)
            for cell, c in fresh['cells'].items():
                s = fp['cells'][cell]
                for k in st.STREAMS:
                    if c['streams'][k]['sha256'] != s['streams'][k]['sha256']:
                        probs.append(f'd{d} {cell} {k}: stream fingerprint differs from the registered one')
                    if c['harness_sha256'][k] != s['harness_sha256'][k] or st.mapping_digest(s['harness'][k]) != s['harness_sha256'][k]:
                        probs.append(f'd{d} {cell} {k}: harness mapping hash')
                    if c['cert_sha256'][k] != s['cert_sha256'][k] or st.cert_digest(s['cert'][k]) != s['cert_sha256'][k]:
                        probs.append(f'd{d} {cell} {k}: certified baseline hash differs from the re-derivation')
                    try:
                        st.load_stream(st.STORE, d, cell, k)
                    except st.StreamFingerprintError as ex:
                        probs.append(str(ex))
                if s['streams']['packed']['sha256'] in {s['streams'][f'single{i}']['sha256'] for i in range(4)}:
                    probs.append(f'd{d} {cell}: a single fingerprint equals the packed one')
            for k in st.STREAMS:
                if fresh['strip'][k]['sha256'] != fp['strip'][k]['sha256']:
                    probs.append(f'd{d} strip {k}: fingerprint')
            probs += fresh['problems']
    else:
        rep['note'] = 'not registered yet: stored fingerprints not compared'
    rep['circuit_shots'] = st.ledger_delta(before)
    _record('ic_stats_precondition_mismatch_count', 'preconditions', probs, rep)


def test_cost_ledger():
    probs, rep = [], {}
    fx = st.cost_fixtures()
    rep['fixtures'] = fx
    if not fx['ok']:
        probs.append(f'cost fixtures {fx}')
    for d in st.DCOLORS:
        c = st.cost_ledgers(d)
        probs += c['problems']
        rep[d] = {k: v for k, v in c.items() if k != 'rows'} | {'K_c': [c['rows'][str(i)]['K'] for i in range(4)]}
        if c['C_per_attempt'] != sum(c['rows'][str(i)]['K'] for i in range(4)) or c['C_per_attempt'] <= 0:
            probs.append(f'd{d}: C != sum K_c')
        if 'not a device time' not in c['convention']:
            probs.append('convention does not state "not a device time"')
        if _registered():
            stored = st.load_fingerprints(st.STORE, d)['cost']
            if st.strip_volatile(json.loads(st.dumps({k: v for k, v in c.items() if k != 'problems'}))) != st.strip_volatile(stored):
                probs.append(f'd{d}: stored cost ledger differs from the re-derivation')
    _record('ic_stats_cost_ledger_mismatch_count', 'cost', probs, rep)


# ── negative controls ─────────────────────────────────────────────────────

def test_record_mapping_controls():
    probs, rep = [], {}
    before = dict(st.SHOT_LEDGER)
    if not _registered():
        probs.append('registration missing: the certified baseline must be stored before fault injection')
    else:
        for d in st.DCOLORS:
            r = st.record_mapping_controls(st.STORE, d)
            rep[d] = r
            for name, row in r['rows'].items():
                if row['misses']:
                    probs.append(f'd{d} {name}: {row}')
            if not r['fixture']['ok']:
                probs.append(f'd{d}: hand fixture {r["fixture"]}')
            if not r['cert_unchanged']:
                probs.append(f'd{d}: certified baseline hash changed')
            if set(r['rows']) != {'R1_packed_rec_r_to_r-1', 'R2_alias_other_ic_record', 'R3a_swap_ownership', 'R3b_mask_off_by_one',
                                  'R4_single_rec_r_to_r-1'}:
                probs.append(f'd{d}: controls {sorted(r["rows"])}')
    rep['circuit_shots'] = st.ledger_delta(before)
    _record('ic_stats_negative_control_miss_count', 'record_mapping', probs, rep)


def _tiny(tmp_path: Path, name: str) -> st.Store:
    s = st.tiny_store(tmp_path / name)
    st.clone_registration(st.STORE, s)
    st.generate(s, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
    st.generate(s, 'pilot', 3)
    st.run_zero_control(s, 3)
    st.record_provenance(s, 'verification store')
    return s


def _copy(s: st.Store, tmp_path: Path, name: str) -> st.Store:
    dst = tmp_path / name
    shutil.copytree(s.root, dst)
    return dataclasses.replace(s, root=dst)


def _raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _flip_valid(store: st.Store, gid: str, stream: str, b: int, *, consistent: bool = False) -> None:
    """Flip one bit inside the NPY payload (format and length stay valid); ``consistent`` also rewrites the manifest
    digest and the generation record, so only a replay can detect it."""
    root = st.gen_dir(store, gid)
    dp = root / stream / f'b{b:02d}.npy'
    arr = st.npy_load(dp.read_bytes()).copy()
    arr[0] ^= 1
    data = st.npy_bytes(arr)
    dp.write_bytes(data)
    if consistent:
        mp = root / stream / f'b{b:02d}.json'
        man = json.loads(mp.read_text())
        man['data_sha256'] = st.sha256_bytes(data)
        mb = st.dumps(man).encode()
        mp.write_bytes(mb)
        gp = root / 'generation.json'
        doc = json.loads(gp.read_text())
        for r in doc['batches']:
            if (r['stream'], r['batch']) == (stream, b):
                r['data_sha256'], r['manifest_sha256'] = man['data_sha256'], st.sha256_bytes(mb)
        gp.write_text(st.dumps(doc))


ENTRY_ERRORS = (st.IntegrityError, st.ProvenanceError, st.ImmutableError)


def _rejected_everywhere(store: st.Store) -> bool:
    """generate (completed-generation path), write_outputs (nothing written) and verify_raw all reject."""
    gen = _raises(lambda: st.generate(store, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), ENTRY_ERRORS)
    out = _raises(lambda: st.write_outputs(store), ENTRY_ERRORS) and not store.path('aggregate.json').exists()
    return gen and out and bool(st.verify_raw(store, replay='full')['problems'])


def _partial(store: st.Store, gid: str, stream: str, b: int, *, keep_data: bool) -> Path:
    root = st.gen_dir(store, gid)
    (root / 'generation.json').unlink()
    (root / stream / f'b{b:02d}.json').unlink()
    if not keep_data:
        (root / stream / f'b{b:02d}.npy').unlink()
    return root


def _entry_point_controls(base: st.Store, tmp_path: Path, monkeypatch, gid0: str) -> dict[str, bool]:
    det = {}
    # F2: the entry points themselves refuse corrupted raw data
    c = _copy(base, tmp_path, 'ep_bitflip')
    _flip_valid(c, gid0, 'packed', 1)
    det['entry_valid_npy_bitflip'] = _rejected_everywhere(c)
    c = _copy(base, tmp_path, 'ep_consistent')
    _flip_valid(c, gid0, 'single0', 0, consistent=True)
    det['entry_consistent_forgery_needs_replay'] = not st.verify_generation(c, gid0)[0] and _rejected_everywhere(c)
    c = _copy(base, tmp_path, 'ep_missing')
    (st.gen_dir(c, gid0) / 'single1' / 'b00.npy').unlink()
    det['entry_missing_data_file'] = _rejected_everywhere(c)
    c = _copy(base, tmp_path, 'ep_hetero')
    mp = st.gen_dir(c, gid0) / 'single3' / 'b00.json'
    man = json.loads(mp.read_text())
    man['harness_sha256'] = '0' * 64
    mp.write_text(st.dumps(man))
    det['entry_heterogeneous_manifest'] = _rejected_everywhere(c)
    c = _copy(base, tmp_path, 'ep_orphan_extra')
    shutil.copy(st.gen_dir(c, gid0) / 'packed' / 'b00.npy', st.gen_dir(c, gid0) / 'packed' / 'b05.npy')
    det['entry_extra_data_file'] = _rejected_everywhere(c)
    # F3: interrupted commit (data stored, manifest not), exclusion inventory, excluded tampering
    c = _copy(base, tmp_path, 'ep_interrupted')
    root = _partial(c, gid0, 'packed', 1, keep_data=True)
    inv = st.batch_inventory(root)
    reg = st.disk_registry(c)
    det['interrupted_data_seen'] = inv['data_only'] == [('packed', 1)]
    det['interrupted_key_registered'] = tuple(st.location_key(c, gid0, 'packed', 1)) in reg.keys
    det['interrupted_rejected'] = bool(st.verify_raw(c, replay='none')['problems']) and _raises(lambda: st.write_outputs(c), ENTRY_ERRORS)
    det['interrupted_shots_counted'] = st.shot_accounting(c, st.approved_generations(c)[0])['unapproved_unexcluded_stored'] == 640
    c2 = _copy(c, tmp_path, 'ep_interrupted_excluded')
    e = st.exclude_generation(c2, gid0, 'interrupted commit')
    det['excluded_counts_uncommitted_data'] = e['shots'] == 640 and e['data_without_manifest'] == 1 and not st.excluded_problems(c2)
    st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
    det['interrupted_resume_reproduces_and_commits'] = not st.verify_raw(c, replay='full')['problems']
    c = _copy(base, tmp_path, 'ep_interrupted_corrupt')
    root = _partial(c, gid0, 'packed', 1, keep_data=True)
    _flip_valid(c, gid0, 'packed', 1)
    det['interrupted_corrupt_data_refused'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), ENTRY_ERRORS) \
        and not (root / 'packed' / 'b01.json').exists()
    c = _copy(base, tmp_path, 'ep_excluded_tamper')
    st.exclude_generation(c, gid0, 'negative control')
    st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
    clean_before = not st.verify_raw(c, replay='none')['problems']
    _flip_valid(c, gid0, 'single2', 1)
    det['excluded_data_tamper'] = clean_before and any('excluded files changed' in p for p in st.verify_raw(c, replay='none')['problems'])
    # F1: configuration, environment and sampling source on the real generation path
    c = _copy(base, tmp_path, 'ep_env')
    fp = json.loads(c.path('fingerprints_d3.json').read_text())
    fp['versions']['stim'] = '0.0.0'
    c.path('fingerprints_d3.json').write_text(st.dumps(fp))
    det['environment_mismatch'] = _rejected_everywhere(c) and _raises(lambda: st.generate(c, 'pilot', 3), st.ProvenanceError)
    c = _copy(base, tmp_path, 'ep_config')
    cfg = json.loads(c.path('config.json').read_text())
    cfg['batch_shots'] = 32
    c.path('config.json').write_text(st.dumps(cfg))
    det['config_mismatch'] = _rejected_everywhere(c)
    # F1: an unattested module / sampling source is refused by generate and run_zero_control themselves, before writing
    c = _copy(base, tmp_path, 'ep_source_digest')
    _partial(c, gid0, 'single2', 1, keep_data=False)
    c.path('zero_control_d3.json').unlink()
    snap = _files(c)
    monkeypatch.setattr(st, 'module_sha256', lambda: 'f' * 64)
    det['source_digest_generate_refused'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), st.ProvenanceError)
    det['source_digest_zero_control_refused'] = _raises(lambda: st.run_zero_control(c, 3), st.ProvenanceError)
    monkeypatch.undo()
    det['source_digest_nothing_written'] = _files(c) == snap
    c = _copy(base, tmp_path, 'ep_source_behaviour')
    _partial(c, gid0, 'single2', 1, keep_data=False)
    snap = _files(c)
    orig = st.encode
    monkeypatch.setattr(st, 'encode', lambda stream, passed: orig(stream, ~passed))
    det['source_change_refused_before_write'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0),
                                                        st.ProvenanceError) and _files(c) == snap
    monkeypatch.undo()
    cur = st.sampling_code_sha256()
    monkeypatch.setattr(st, 'sampling_code_sha256', lambda: cur)        # digest unchanged, behaviour changed
    monkeypatch.setattr(st, 'encode', lambda stream, passed: orig(stream, ~passed))
    det['hidden_behaviour_change_refused_by_replay'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0),
                                                               st.IntegrityError) and _files(c) == snap
    monkeypatch.undo()
    # new manifest digests are verified
    for name, field in (('ep_manifest_sampling_digest', 'sampling_code_sha256'), ('ep_manifest_config_digest', 'config_sha256')):
        c = _copy(base, tmp_path, name)
        _edit_manifest(c, gid0, 'single1', 1, {field: 'f' * 64})
        det[name] = any('digest' in p for p in st.verify_generation(c, gid0)[0]) and _rejected_everywhere(c)
    # F2: a damaged later data file of an interrupted generation is found before any batch is written
    c = _copy(base, tmp_path, 'ep_partial_corrupt_later')
    root = _partial(c, gid0, 'packed', 0, keep_data=False)
    (root / 'single3' / 'b00.json').unlink()
    _flip_valid(c, gid0, 'single3', 0)
    snap = _files(c)
    det['partial_corrupt_later_refused_before_write'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0),
                                                                ENTRY_ERRORS) and _files(c) == snap
    return det


def _ok(fn, log: dict, name: str) -> bool:
    try:
        fn()
        return True
    except Exception as ex:          # recorded, then counted as a miss
        log[name] = f'{type(ex).__name__}: {str(ex)[:200]}'
        return False


def test_first_run_lifecycle(tmp_path, monkeypatch):
    """Positive control of the write-path source rule on fresh stores registered with the current module and without
    any copied provenance: first generation -> later generation -> p = 0 control -> attestation -> verified
    aggregation, and an interrupted first generation resumed under the registered source; a changed source is still
    refused before writing."""
    probs, rep, ok, errors = [], {}, {}, {}
    before = dict(st.SHOT_LEDGER)
    if not _registered():
        _record('ic_stats_negative_control_miss_count', 'first_run', ['registration missing'], {})
        return
    gid0 = st.gen_id('analysis', 3, st.PILOT_NOISE_INDEX, 0, 0)
    s = st.tiny_store(tmp_path / 'fresh')
    st.clone_registration(st.STORE, s, fresh=True)
    ok['fresh_store_without_provenance'] = not s.path('provenance.json').exists() and not st.scan_generations(s)
    ok['first_generation'] = _ok(lambda: st.generate(s, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), errors, 'first_generation')
    ok['later_generation'] = _ok(lambda: st.generate(s, 'pilot', 3), errors, 'later_generation')
    ok['zero_control_after_samples'] = _ok(lambda: st.run_zero_control(s, 3), errors, 'zero_control_after_samples')
    c = _copy(s, tmp_path, 'fresh_changed_source')
    _partial(c, gid0, 'single2', 1, keep_data=False)
    snap = _files(c)
    monkeypatch.setattr(st, 'module_sha256', lambda: 'f' * 64)
    ok['changed_source_refused'] = _raises(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), st.ProvenanceError)
    monkeypatch.undo()
    ok['changed_source_nothing_written'] = _files(c) == snap
    ok['attestation'] = _ok(lambda: st.record_provenance(s, 'first-run positive control'), errors, 'attestation')
    raw = st.verify_raw(s, replay='full')
    ok['verified_after_attestation'] = not raw['problems']
    ok['aggregation'] = _ok(lambda: st.write_outputs(s), errors, 'aggregation') and not st.verify_outputs(s)
    c = _copy(s, tmp_path, 'fresh_attested_resume')
    _partial(c, gid0, 'single0', 1, keep_data=False)
    ok['attested_resume'] = _ok(lambda: st.generate(c, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), errors, 'attested_resume') \
        and not st.verify_generation(c, gid0)[0]
    # interrupted first generation (one batch absent, one data file without manifest), no provenance anywhere
    s2 = st.tiny_store(tmp_path / 'fresh_interrupted')
    st.clone_registration(st.STORE, s2, fresh=True)
    st.generate(s2, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
    root = _partial(s2, gid0, 'packed', 1, keep_data=False)
    (root / 'single1' / 'b01.json').unlink()
    ok['interrupted_first_generation_resumed'] = _ok(lambda: st.generate(s2, 'analysis', 3, st.PILOT_NOISE_INDEX, 0), errors,
                                                     'interrupted_first_generation_resumed') \
        and not st.verify_generation(s2, gid0)[0] and not st.load_provenance(s2)
    ok['interrupted_then_later_generation'] = _ok(lambda: st.generate(s2, 'pilot', 3), errors, 'interrupted_then_later_generation')
    rep.update(checks=ok, errors=errors, raw_problems=raw['problems'][:5], circuit_shots=st.ledger_delta(before))
    probs += [f'{k} failed' for k, v in ok.items() if not v]
    _record('ic_stats_negative_control_miss_count', 'first_run', probs, rep)


def _files(store: st.Store) -> dict[str, str]:
    return {p.relative_to(store.root).as_posix(): st.sha256_bytes(p.read_bytes()) for p in sorted(Path(store.root).rglob('*')) if p.is_file()}


def _edit_manifest(store: st.Store, gid: str, stream: str, b: int, fields: dict) -> None:
    """Rewrite manifest fields and keep the generation record consistent (only the field checks can detect it)."""
    root = st.gen_dir(store, gid)
    mp = root / stream / f'b{b:02d}.json'
    man = json.loads(mp.read_text())
    man.update(fields)
    mb = st.dumps(man).encode()
    mp.write_bytes(mb)
    gp = root / 'generation.json'
    doc = json.loads(gp.read_text())
    for r in doc['batches']:
        if (r['stream'], r['batch']) == (stream, b):
            r['manifest_sha256'] = st.sha256_bytes(mb)
    gp.write_text(st.dumps(doc))


def test_negative_controls(tmp_path, monkeypatch):
    probs, rep = [], {}
    det: dict[str, bool] = {}
    if not _registered():
        _record('ic_stats_negative_control_miss_count', 'others', ['registration missing'], {})
        return
    before = dict(st.SHOT_LEDGER)
    base = _tiny(tmp_path, 'base')
    clean = st.verify_raw(base, replay='full')
    det['normal_tiny_store_clean'] = not clean['problems']
    rep['tiny_clean'] = clean['problems'][:5]
    # RNG: duplicate key / seed, excluded keys never reused, disk duplicate
    reg = st.KeyRegistry()
    k0 = (st.NS_FIXTURE, 77, 0)
    reg.add('a', k0, st.stim_seed(k0))
    det['rng_duplicate_key'] = _raises(lambda: reg.add('b', k0, st.stim_seed(k0)), st.DuplicateKeyError)
    det['rng_duplicate_seed'] = _raises(lambda: reg.add('c', (st.NS_FIXTURE, 77, 1), st.stim_seed(k0)), st.DuplicateKeyError)
    det['rng_seed_not_derived'] = _raises(lambda: reg.add('d', (st.NS_FIXTURE, 77, 2), 12345), st.DuplicateKeyError)
    ex = _copy(base, tmp_path, 'excluded')
    gid0 = st.gen_id('analysis', 3, st.PILOT_NOISE_INDEX, 0, 0)
    st.exclude_generation(ex, gid0, 'negative control')
    det['rng_excluded_attempt_not_reused'] = _raises(lambda: st.generate(ex, 'analysis', 3, st.PILOT_NOISE_INDEX, 0, attempt=0),
                                                     st.DuplicateKeyError)
    g1 = st.generate(ex, 'analysis', 3, st.PILOT_NOISE_INDEX, 0)
    det['rng_regenerated_with_attempt_plus_1'] = g1['attempt'] == 1 and not st.verify_raw(ex, replay='none')['problems']
    acc = st.shot_accounting(ex, st.approved_generations(ex)[0])
    det['excluded_shots_counted'] = acc['excluded_stored'] == 5 * 2 * 64 and acc['excluded'][0]['recorded_shots'] == 640
    dup = _copy(ex, tmp_path, 'dupkey')
    g1dir = st.gen_dir(dup, st.gen_id('analysis', 3, st.PILOT_NOISE_INDEX, 0, 1))
    g0dir = st.gen_dir(dup, gid0)
    shutil.copy(g0dir / 'packed' / 'b00.json', g1dir / 'packed' / 'b00.json')
    shutil.copy(g0dir / 'packed' / 'b00.npy', g1dir / 'packed' / 'b00.npy')
    det['rng_disk_duplicate_key'] = _raises(lambda: st.disk_registry(dup), st.DuplicateKeyError) and bool(st.verify_raw(dup, replay='none')['problems'])
    # masks: neighbour, shift, -9 selection rejected by the certified-mapping guard
    harness, cert = st.cell_harness(st.STORE, 3, f'p{st.PILOT_NOISE_INDEX}', 'packed')
    m = harness['masks']
    n_det = len(cert['A'])
    packed = st.load_stream(st.STORE, 3, f'p{st.PILOT_NOISE_INDEX}', 'packed')
    coords = st.as_circuit(packed.insts).get_detector_coordinates()
    minus9 = [i for i in m[0] if len(coords[i]) >= 5 and coords[i][4] == -9]
    variants = {'mask_neighbour': [m[1]] + m[1:], 'mask_shift': [sorted({i + 1 for i in m[0] if i + 1 < n_det})] + m[1:],
                'mask_minus9': [minus9] + m[1:]}
    rep['minus9_size'] = [len(minus9), len(m[0])]
    for name, masks in variants.items():
        det[name] = masks[0] != m[0] and _raises(lambda: st.guard_mapping(dict(harness, masks=masks), cert), st.MappingGuardError)
    # boundary: the B_read stream is not the registered B_open stream and carries end MPP products
    s3 = st.build_sampler(3, st.PILOT_NOISE_INDEX)
    bread = st.Stream('packed', list(s3.merged_cult_instructions), s3.num_qubits)
    det['boundary_B_read_fingerprint'] = _raises(lambda: st.run_stream(bread, harness, 2, 0, expected_sha=packed.sha256), st.StreamFingerprintError)
    from cultiv import _ic_internal_packing as ip
    det['boundary_end_mpp'] = st.end_mpp_count(ip.atomize(bread.insts, {i: ip.geo.canon(q) for q, i in s3.master_q2i.items()}))['end_mpp'] > 0
    # a "single" reference obtained from the packed circuit is rejected
    single_sha = st.stream_record(st.STORE, 3, f'p{st.PILOT_NOISE_INDEX}', 'single0')['sha256']
    fake = st.Stream('single0', packed.insts, packed.num_qubits)
    filt = st.Stream('single0', [x for x in packed.insts if x.name != 'DETECTOR' or int(x.gate_args_copy()[5]) == 0], packed.num_qubits)
    det['packed_used_as_single'] = _raises(lambda: st.guard_stream(fake, single_sha), st.StreamFingerprintError)
    det['packed_filtered_as_single'] = _raises(lambda: st.guard_stream(filt, single_sha), st.StreamFingerprintError)
    # extra postselection: added detectors / changed rule rejected; a batch with discarded all-fail shots rejected
    det['postselection_extra_detectors'] = _raises(lambda: st.guard_mapping(dict(harness, masks=[m[0] + m[1]] + m[1:]), cert), st.MappingGuardError)
    det['postselection_rule_changed'] = _raises(lambda: st.guard_mapping(dict(harness, postselection='any IC pass and observable'), cert),
                                                st.MappingGuardError)
    ps_store = _copy(base, tmp_path, 'postsel')
    gdir = st.gen_dir(ps_store, gid0)
    arr = st.npy_load((gdir / 'packed' / 'b00.npy').read_bytes())
    kept = arr[arr != 0] if (arr == 0).any() else arr[1:]
    data = st.npy_bytes(kept)
    (gdir / 'packed' / 'b00.npy').write_bytes(data)
    man = json.loads((gdir / 'packed' / 'b00.json').read_text())
    man['data_sha256'], man['shots'] = st.sha256_bytes(data), int(kept.shape[0])
    (gdir / 'packed' / 'b00.json').write_text(st.dumps(man))
    det['postselection_discarded_shots'] = bool(st.verify_raw(ps_store, replay='none')['problems'])
    # batches: tampered, duplicated, missing, heterogeneous fingerprint
    t = _copy(base, tmp_path, 'tamper')
    p = st.gen_dir(t, gid0) / 'single1' / 'b01.npy'
    b = bytearray(p.read_bytes())
    b[-1] ^= 1
    p.write_bytes(bytes(b))
    det['batch_tampered'] = bool(st.verify_raw(t, replay='none')['problems'])
    t = _copy(base, tmp_path, 'duplicate')
    gd = st.gen_dir(t, gid0) / 'single2'
    shutil.copy(gd / 'b00.npy', gd / 'b01.npy')
    shutil.copy(gd / 'b00.json', gd / 'b01.json')
    det['batch_duplicated'] = bool(st.verify_raw(t, replay='none')['problems'])
    t = _copy(base, tmp_path, 'missing')
    (st.gen_dir(t, gid0) / 'single3' / 'b01.npy').unlink()
    det['batch_missing'] = bool(st.verify_raw(t, replay='none')['problems'])
    t = _copy(base, tmp_path, 'hetero')
    mp = st.gen_dir(t, gid0) / 'packed' / 'b01.json'
    man = json.loads(mp.read_text())
    man['stream_sha256'] = '0' * 64
    mp.write_text(st.dumps(man))
    det['batch_heterogeneous_fingerprint'] = bool(st.verify_raw(t, replay='none')['problems'])
    det.update(_entry_point_controls(base, tmp_path, monkeypatch, gid0))
    # aggregate forgeries
    agg = st.write_outputs(base)
    det['aggregate_clean'] = not st.verify_outputs(base)
    for name, fn in (('aggregate_value_forged', lambda d: d['cells'][0]['patterns'].__setitem__(0, d['cells'][0]['patterns'][0] + 1)),
                     ('aggregate_flag_forged', lambda d: d.__setitem__('holm_flags', ['forged']))):
        f = _copy(base, tmp_path, name)
        doc = json.loads(f.path('aggregate.json').read_text())
        fn(doc)
        f.path('aggregate.json').write_text(st.dumps(doc))
        det[name] = bool(st.verify_outputs(f, agg))
    f = _copy(base, tmp_path, 'svg_forged')
    f.path('pass_rates.svg').write_text(f.path('pass_rates.svg').read_text().replace('Holm flags', 'Holm  flags'))
    det['svg_forged'] = bool(st.verify_outputs(f, agg))
    # alpha change
    a = _copy(base, tmp_path, 'alpha')
    pre = json.loads(a.path('preregistration.json').read_text())
    pre['preregistration']['tests']['alpha'] = 0.05
    pre['sha256'] = st.digest(pre['preregistration'])
    a.path('preregistration.json').write_text(st.dumps(pre))
    det['alpha_changed'] = bool(st.verify_preregistration_file(a)) and _raises(lambda: st.aggregate(a), (st.RegistrationError, st.IntegrityError))
    # zero successes and degenerate columns
    zero = st.cost_per_output(100.0, 0, 50)
    allfail = [0] * 16
    allfail[0] = 20
    rt = st.randomization_test(allfail, 999, st.rng_for((st.NS_FIXTURE, 78)))
    det['zero_success_undefined'] = (zero['point'] is None and zero['interval'][1] is None and st.dp_stats(allfail)['wald'] is None
                                     and st.cost_per_passing_ic(100.0, st.passing_ic_stats(allfail))['point'] is None
                                     and rt['p_X2'] == 1.0 and rt['p_D_P'] == 1.0 and rt['conditional_constant'] == {'X2': True, 'D_P': True})
    # restoration conflict: nothing is copied
    dst = tmp_path / 'restore'
    inv = st.restoration_inventory()
    victim = dst / inv['rows'][0]['path']
    victim.parent.mkdir(parents=True)
    victim.write_bytes(b'conflict')
    det['restoration_conflict'] = _raises(lambda: st.restore_snapshot(dest_root=dst), st.RestorationConflict) and \
        sum(1 for x in dst.rglob('*') if x.is_file()) == 1
    rep['detected'] = det
    rep['circuit_shots'] = st.ledger_delta(before)
    probs += [f'{k} not detected' for k, v in det.items() if not v]
    _record('ic_stats_negative_control_miss_count', 'others', probs, rep)


# ── data: raw integrity, shots, zero control, re-aggregation ──────────────

def test_zero_noise_control():
    probs, rep = [], {}
    for d in st.DCOLORS:
        path = st.STORE.path(f'zero_control_d{d}.json')
        if not path.exists():
            probs.append(f'zero_control_d{d}.json missing')
            continue
        payload = json.loads(path.read_text())
        probs += st.zero_control_problems(st.STORE, d, payload)
        before = dict(st.SHOT_LEDGER)
        try:
            st.run_zero_control(st.STORE, d)
        except (st.ImmutableError, st.ProvenanceError) as ex:
            probs.append(f'd{d}: re-run differs: {ex}')
        if payload['prereg_sha256'] != st.preregistration_sha():
            probs.append(f'd{d}: zero control pre-registration hash')
        rep[d] = {k: {x: v[x] for x in ('shots', 'all_pass_shots', 'detector_fires', 'dem_mechanisms')} for k, v in payload['rows'].items()}
        rep[f'd{d}_rerun_circuit_shots'] = st.ledger_delta(before)
    _record('ic_stats_zero_noise_control_mismatch_count', 'zero_control', probs, rep)


def test_raw_batches():
    before = dict(st.SHOT_LEDGER)
    r = st.verify_raw(st.STORE, replay='full')
    probs = list(r['problems'])
    if r['batches'] != 900:
        probs.append(f'{r["batches"]} approved analysis batches != 900')
    if len(r['replay_first']) != 30 or r['replay_first_shots'] != 307200:
        probs.append(f'pre-registered replay {len(r["replay_first"])} streams / {r["replay_first_shots"]} shots != 30 / 307200')
    full = r['replay_full']
    if (full['batches'], full['shots']) != (910, 9_318_400) or full['bytes_mismatch'] or full['detector_mismatch_shots'] \
            or full['pass_mismatch_shots']:
        probs.append(f'full replay {full} != 910 batches / 9318400 shots without mismatch')
    _record('ic_stats_raw_batch_integrity_mismatch_count', 'raw', probs,
            {'batches': r['batches'], 'totals': r['totals'], 'replay_first': r['replay_first'], 'replay_full': full,
             'approved': r['approved'], 'provenance': st.load_provenance(st.STORE),
             'stored_module_hashes': st.stored_module_hashes(st.STORE), 'circuit_shots': st.ledger_delta(before)})


def test_shot_totals():
    probs = []
    approved, p2 = st.approved_generations(st.STORE)
    probs += p2
    acc = st.shot_accounting(st.STORE, approved)
    want = {'analysis_stored': 9_216_000, 'zero_control_stored': 10_240, 'pilot_stored': 102_400, 'stored_total_approved': 9_328_640,
            'replay_per_verification_run': 307_200, 'full_replay_per_verification_run': 9_318_400, 'unapproved_unexcluded_stored': 0}
    probs += [f'{k}: {acc[k]} != {v}' for k, v in want.items() if acc[k] != v]
    if acc['stored_total_including_excluded'] != acc['stored_total_approved'] + acc['excluded_stored'] + acc['unapproved_unexcluded_stored']:
        probs.append('stored total including excluded generations')
    for e in acc['excluded']:
        if e['recorded_shots'] != e['recounted_shots']:
            probs.append(f'{e["generation"]}: excluded shots recorded {e["recorded_shots"]} != recounted {e["recounted_shots"]}')
    for (kind, d, pi, s), gid in approved.items():
        doc = json.loads((st.gen_dir(st.STORE, gid) / 'generation.json').read_text())
        if doc['shots_total'] != (512_000 if kind == 'analysis' else 51_200):
            probs.append(f'{gid}: {doc["shots_total"]} shots')
    agg_path = st.STORE.path('aggregate.json')
    if agg_path.exists():
        if json.loads(agg_path.read_text())['shots'] != json.loads(st.dumps(acc)):
            probs.append('aggregate shot table differs from the recount')
    else:
        probs.append('aggregate.json missing')
    _record('ic_stats_shot_total_mismatch_count', 'shots', probs, {'accounting': acc})


def test_reaggregation(tmp_path):
    probs, rep = [], {}
    if not st.STORE.path('aggregate.json').exists():
        _record('ic_stats_reaggregation_mismatch_count', 'reaggregation', ['aggregate.json missing'], {})
        return
    before = dict(st.SHOT_LEDGER)
    fresh = st.aggregate(st.STORE)
    rep['circuit_shots'] = st.ledger_delta(before)        # aggregation re-verifies with a full replay
    if rep['circuit_shots'] != {'verification:replay_full': 9_318_400}:
        probs.append(f'aggregation replay shots {rep["circuit_shots"]} != full replay 9318400')
    probs += st.verify_outputs(st.STORE, fresh)
    rep['holm_flags'] = fresh['holm_flags']
    rep['family_size'] = fresh['family_size']
    forg = {}
    for name, edit in (('count', lambda t: t.replace('"n_packed": 307200', '"n_packed": 307201', 1)),
                       ('table', lambda t: t + ' '), ('svg', lambda t: t.replace('</svg>', '<!-- -->\n</svg>'))):
        dst = tmp_path / name
        dst.mkdir()
        for f in st.OUTPUT_FILES:
            shutil.copy(st.STORE.path(f), dst / f)
        target = {'count': 'aggregate.json', 'table': 'tables.md', 'svg': 'dependence.svg'}[name]
        (dst / target).write_text(edit((dst / target).read_text()))
        forg[name] = bool(st.verify_outputs(dataclasses.replace(st.STORE, root=dst), fresh))
    rep['forgeries_rejected'] = forg
    probs += [f'forgery {k} not rejected' for k, v in forg.items() if not v]
    _record('ic_stats_reaggregation_mismatch_count', 'reaggregation', probs, rep)
