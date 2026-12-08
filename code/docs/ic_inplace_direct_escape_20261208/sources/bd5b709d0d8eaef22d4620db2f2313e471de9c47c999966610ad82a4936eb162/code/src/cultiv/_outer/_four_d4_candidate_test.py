import json
import os
from pathlib import Path
import pytest

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_geometry as fg
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _metrics


def test_g3_local_candidate_distance(tmp_path):
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kA_local_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=0, side='W', cand='g3o0kA')
    code = built['code']
    report = {'candidate': path.name, 'code_check': ci.code_check(code),
              'physical_acceptance': False, 'P1_required': 15}
    distances = ci.code_distances(code, brute=False, stim_cross=False)
    for basis in 'XZ':
        if distances[basis]['status'] != 'exact':
            distances[basis] = fg.milp_distance(code, basis, time_limit=60)
    report['distances'] = distances
    report['P1_passed'] = all(row['status'] == 'exact' and row['value'] >= 15 for row in distances.values())
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3_candidate_distance.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_distance_tool_mismatch_count', 'd4_g3_actual_static_distance', [], report)


def test_g3_local_candidate_hardware(tmp_path):
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kA_local_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=0, side='W', cand='g3o0kA')
    result = realisation.realise(built)
    report = {k: v for k, v in result.items() if k != 'rc'}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3_candidate_hardware.json').write_text(json.dumps(report, indent=2, default=str)+'\n')
    if 'rc' in result:
        (folder / 'd4_g3_candidate_round.stim').write_text(str(result['rc']['circuit']))
    _metrics.record('four_d4_actual_round_tool_mismatch_count', 'd4_g3_actual_round', [], report)


def test_batch_candidate_exact_distance(tmp_path):
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=0, side='W', cand='g3o0kB')
    code = built['code']
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    report = {'candidate': path.name, 'physical_acceptance': False, 'distances': {}}
    for basis in ('Z', 'X'):
        row = fg.split_distance(code, basis, max_hyper=16)
        if row['status'] != 'exact':
            row = dict(fg.milp_distance(code, basis, time_limit=300), split=row)
        report['distances'][basis] = row
        (folder / 'd4_batch_candidate_distance.json').write_text(json.dumps(report, indent=2)+'\n')
    report['P1_passed'] = all(r['status'] == 'exact' and r['value'] >= 15 for r in report['distances'].values())
    (folder / 'd4_batch_candidate_distance.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_distance_tool_mismatch_count', 'd4_batch_candidate_distance', [], report)


@pytest.mark.parametrize('c,side,cand', [(0, 'W', 'g3o0kB'), (1, 'N', 'g3o0kA'),
                                      (2, 'N', 'g3o0kB'), (3, 'S', 'g3o0kA')])
def test_batch_candidate_hardware_and_instrument(tmp_path, c, side, cand):
    path = Path(__file__).resolve().parents[3] / f'docs/outer/d4_d3c{c}{side}_{cand}_distance_candidate_20261118.json'
    built = candidate.rebuild(path, d=3, c=c, side=side, cand=cand)
    result = realisation.realise(built)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    report = {k: v for k, v in result.items() if k != 'rc'}
    name = 'd4_batch_candidate' if c == 0 else f'd4_d3c{c}{side}_candidate'
    (folder / (name+'_hardware.json')).write_text(json.dumps(report, indent=2, default=str)+'\n')
    if 'rc' in result:
        (folder / (name+'_round.stim')).write_text(str(result['rc']['circuit']))
    _metrics.record('four_d4_actual_round_tool_mismatch_count', name+'_round',
                    [] if result.get('ok') else [f'actual round failed at {result.get("stage")}'], report)
