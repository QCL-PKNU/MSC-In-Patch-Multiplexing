"""D4 gate/window diagnostics; no production adoption.

The saved g3A fixture fails P1. The current g3B fixture has exact X=32,
Z=15 but still requires full window and production acceptance.
"""

import json
import os
from pathlib import Path

from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


def _signed_relation_audit(window, gate, record_map):
    from cultiv._outer._four_boundary_frame_validation_test import _signed_parities
    from cultiv._outer._boundary_frame_algebra import bits
    relations = [(('D', i), d['records']) for i, d in enumerate(window['detectors'])]
    relations += [(('L', i), m) for i, m in sorted(window['observables'].items())]
    mapped, affine = [], []
    for _, mask in relations:
        raw = sign = 0
        for j in bits(mask):
            records, s = record_map[j]
            for r in records:
                raw ^= 1 << r
            sign ^= s
        mapped.append(raw)
        affine.append(sign)
    wc, gc = window['circuit'].without_noise(), gate.without_noise()
    ws = _signed_parities(wc, [m for _, m in relations])
    gs = _signed_parities(gc, mapped)
    bad = []
    for i, ((tag, mask), w, g, s) in enumerate(zip(relations, ws, gs, affine)):
        if w is None or g is None or w != g ^ s:
            # Every reported failure retains the independent protected
            # backward oracle, not just the fast unsigned constraints.
            assert fs._det_value(wc, list(bits(mask))) == w
            assert fs._det_value(gc, list(bits(mapped[i]))) == g
            bad.append({'relation': tag, 'window_records': list(bits(mask)),
                        'gate_records': list(bits(mapped[i])), 'window_sign': w,
                        'gate_sign': g, 'map_sign': s})
    return {'n_relations': len(relations), 'mismatches': bad,
            'physical_acceptance': False, 'ok': not bad}


def test_saved_d4_window_signed_relations(tmp_path):
    import hashlib
    import stim
    from cultiv._outer import REPO_ROOT
    from cultiv._outer import _four_geometry as fg
    from cultiv._construction import _pheno_window as pwin
    from cultiv._construction import _surface_finish_interface as sfi
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kA_local_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=0, side='W', cand='g3o0kA')
    dom = built['dom']
    fwd = fi._FWD['W']
    pt_full = fi.transform_code(dom['pw'], fwd, 'P')
    nt = fi.transform_code(dom['nw'], fwd, 'N')
    mt_full = fi.transform_code(built['code'], fwd, 'M')
    strip = tuple(sorted(fi._map_q(q, fwd) for q in built['strip']))
    spec = sfi.interface_program(fg.measured_code(pt_full), nt, fg.measured_code(mt_full), strip,
                                 merge_rounds=fi.MERGE_ROUNDS, r_end=fi.R_END, p_prep=pt_full)
    window = sfi.build_interface_window(spec, noise=pwin.NOISE_P)
    old = REPO_ROOT / '.collab/checks/20261118-103014-007326/pytest-outer-diagnostic'
    gate = stim.Circuit((old / 'd4_window_gate.stim').read_text())
    metadata = json.loads((old / 'd4_window_mapping.json').read_text())
    assert metadata['round_digest'] == '9a2cb338153f90c5a7fb62db1668464cadf3b24ae44e431d0e382f280044e9a4'
    rmap = {int(j): (rs, s) for j, (rs, s) in metadata['record_map'].items()}
    assert set(rmap) == set(range(window['n_records']))
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_window_ideal.stim').write_text(str(window['circuit']))
    (folder / 'd4_window_metadata.json').write_text(json.dumps(
        {'recmeta': window['recmeta'], 'boundaries': window['boundaries']}, indent=2, default=str)+'\n')
    report = _signed_relation_audit(window, gate, rmap)
    report['inputs'] = {'window_sha256': hashlib.sha256(str(window['circuit']).encode()).hexdigest(),
                        'gate_sha256': hashlib.sha256(str(gate).encode()).hexdigest(),
                        'mapping_sha256': hashlib.sha256((old / 'd4_window_mapping.json').read_bytes()).hexdigest()}
    (folder / 'd4_window_signed_relations.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_window_mapping_mismatch_count', 'd4_g3A_signed_relations',
                    [f'{len(report["mismatches"])} signed relations differ'] if report['mismatches'] else [], report)


def test_actual_d4_window_correspondence(tmp_path):
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=0, side='W', cand='g3o0kB')
    realised = realisation.realise(built, full_instrument=False)
    assert realised.get('hardware', {}).get('ok'), realised
    dom = built['dom']
    gp = fs._cached_patch(3, 0)
    _, rc_gp = fs.adopted_gpad_round(3, 0, gp)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    window, gate, gmap = fs.window_inputs('W', m_work=built['code'], rc=realised['rc'], rc_gp=rc_gp,
                                        ba=dom['ba'], relabel=dom['relabel'], strip=built['strip'],
                                        n_code=dom['n'], gp=gp, merge_rounds=fi.MERGE_ROUNDS)
    (folder / 'd4_window_gate.stim').write_text(str(gate))
    (folder / 'd4_window_ideal.stim').write_text(str(window['circuit']))
    mapping = {'record_map': {str(j): [rs, sign] for j, (rs, sign) in gmap['record_map'].items()},
               'keys': gmap['keys'], 'tick_of_slice': gmap['tick_of_slice'], 'segments': gmap['segments'],
               'data_keys': gmap['data_keys'], 'producers': gmap.get('producers'),
               'round_digest': realised['digest'], 'production_acceptance': False}
    (folder / 'd4_window_mapping.json').write_text(json.dumps(mapping, indent=2, default=str)+'\n')
    (folder / 'd4_window_metadata.json').write_text(json.dumps(
        {'recmeta': window['recmeta'], 'boundaries': window['boundaries'],
         'detectors': window['detectors'], 'observables': window['observables']}, indent=2, default=str)+'\n')
    audit = _signed_relation_audit(window, gate, gmap['record_map'])
    (folder / 'd4_window_signed_relations.json').write_text(json.dumps(audit, indent=2)+'\n')
    _metrics.record('four_d4_window_mapping_mismatch_count', 'd4_g3B_signed_relations',
                    [f'{len(audit["mismatches"])} signed relations differ'] if audit['mismatches'] else [], audit)
    report = fs.window_correspondence(window, gate, gmap, verify='all', merge_rounds=fi.MERGE_ROUNDS,
                                      fj_solver=fs.FjSolverWalsh)
    report['scope'] = 'D4 g3B window software correspondence; static distances X=32/Z=15, no production adoption'
    (folder / 'd4_window_correspondence.json').write_text(json.dumps(report, indent=2, default=str)+'\n')
    problems = report.get('problems', [])
    if not report.get('ok') and not problems:
        problems = [f'window correspondence status {report.get("status")}']
    _metrics.record('four_d4_window_mapping_mismatch_count', 'd4_g3B_window', problems, report)
