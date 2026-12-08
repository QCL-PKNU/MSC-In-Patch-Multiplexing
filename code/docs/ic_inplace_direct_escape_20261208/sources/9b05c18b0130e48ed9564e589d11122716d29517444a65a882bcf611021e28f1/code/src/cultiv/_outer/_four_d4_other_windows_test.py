"""Individual d3 windows: P2 plus raw-frame diagnostics, not common layout."""

import json
import os
from pathlib import Path

import pytest

from cultiv._outer import _metrics
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _four_d4_p2 as p2
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs
from cultiv._outer._four_d4_window_test import _signed_relation_audit


@pytest.mark.parametrize('c,side,cand', [(1, 'N', 'g3o0kA'), (2, 'N', 'g3o0kB'), (3, 'S', 'g3o0kA')])
def test_individual_window_p2_and_raw_frame_diagnostic(tmp_path, c, side, cand):
    source = Path(__file__).resolve().parents[3] / f'docs/outer/d4_d3c{c}{side}_{cand}_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=c, side=side, cand=cand)
    realised = realisation.realise(built, full_instrument=False)
    assert realised.get('hardware', {}).get('ok'), realised
    dom = built['dom']
    gp = fs._cached_patch(3, c)
    _, rc_gp = fs.adopted_gpad_round(3, c, gp)
    window, gate, gmap = fs.window_inputs(side, m_work=built['code'], rc=realised['rc'], rc_gp=rc_gp,
                                        ba=dom['ba'], relabel=dom['relabel'], strip=built['strip'],
                                        n_code=dom['n'], gp=gp, merge_rounds=fi.MERGE_ROUNDS)
    parent = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    folder = parent / f'd3c{c}{side}_{cand}'
    folder.mkdir(exist_ok=True)
    (folder / 'd4_window_gate.stim').write_text(str(gate))
    (folder / 'd4_window_ideal.stim').write_text(str(window['circuit']))
    mapping = {'record_map': {str(j): [rs, sign] for j, (rs, sign) in gmap['record_map'].items()},
               'keys': gmap['keys'], 'tick_of_slice': gmap['tick_of_slice'], 'segments': gmap['segments'],
               'data_keys': gmap['data_keys'], 'producers': gmap.get('producers'),
               'round_digest': realised['digest'], 'production_acceptance': False}
    (folder / 'd4_window_mapping.json').write_text(json.dumps(mapping, indent=2, default=str)+'\n')
    (folder / 'd4_window_metadata.json').write_text(json.dumps(
        {k: window[k] for k in ('recmeta', 'boundaries', 'detectors', 'observables')}, indent=2, default=str)+'\n')
    audit = _signed_relation_audit(window, gate, gmap['record_map'])
    (folder / 'd4_window_signed_relations.json').write_text(json.dumps(audit, indent=2)+'\n')
    report = p2.window_distances(window)
    report.update(raw_frame_mismatches=len(audit['mismatches']),
                  common_layout_accepted=False, production_acceptance=False)
    (folder / 'd4_exact_projected_window_distances.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_p2_distance_mismatch_count', f'd3c{c}{side}_{cand}_individual_P2',
                    [] if report['all_pass'] else ['individual P2 not certified >=15'], report)
