"""Exact input geometry/group comparison before any cross-cell transfer."""

import json
import os
import pytest
from pathlib import Path

from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics
from cultiv._outer import _four_d4_transfer as transfer
from cultiv._outer import _four_d4_realisation as realisation
from cultiv._outer import _four_geometry as fg


def test_grafted_input_isometries(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    old = built['dom']
    report = {'scope': 'input geometry/stabilizer equivalence only; no candidate transfer/adoption', 'cases': {}}
    for c, side in [(1, 'N'), (2, 'N'), (3, 'S')]:
        for colour in ('A', 'B'):
            dom = fs.seam_domain(3, c, side, f'g3o0k{colour}', 'D3')
            matches = []
            for swap in (False, True):
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        def linear(x, y):
                            return (sx*y, sy*x) if swap else (sx*x, sy*y)
                        pts = [linear(*q) for q in old['pw'].data]
                        shift = tuple(min(q[i] for q in dom['pw'].data)-min(q[i] for q in pts) for i in range(2))
                        def transform(x, y):
                            a, b = linear(x, y)
                            return a+shift[0], b+shift[1]
                        if any({transform(*q) for q in old[key].data} != set(dom[key].data) for key in ('pw', 'nw')):
                            continue
                        mapped = {key: fi.transform_code(old[key], transform) for key in ('pw', 'nw')}
                        groups = all(fi.same_group(mapped[key], dom[key]) for key in mapped)
                        tiles = all(set(mapped[key].tiles) == set(dom[key].tiles) for key in mapped)
                        matches.append({'swap': swap, 'sx': sx, 'sy': sy, 'shift': shift,
                                        'same_input_groups': groups, 'same_physical_tiles': tiles})
            report['cases'][f'd3c{c}{side}g3{colour}'] = matches
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_input_isometries.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_transfer_tool_mismatch_count', 'd4_input_isometries', [], report)


@pytest.mark.parametrize('c,side,colour,sx,sy,dx,dy', [
    (1, 'N', 'A', -1, -1, 14, 14),
    (2, 'N', 'B', 1, -1, 0, 14),
    (3, 'S', 'A', -1, 1, 14, 0),
])
def test_isometric_candidate_outside_target_domain_rejected(tmp_path, c, side, colour, sx, sy, dx, dy):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    cand = f'g3o0k{colour}'
    dom = d4.augmented_domain(fs.seam_domain(3, c, side, cand, 'D3'), 'D4b', include_rho=True)
    with pytest.raises(transfer.DomainTransferError) as error:
        transfer.transfer(built, dom, lambda x, y: (sx*y+dx, sy*x+dy))
    assert error.value.missing
    report = {'status': 'direct_transfer_rejected', 'missing_checks': error.value.missing,
              'physical_acceptance': False,
              'scope': 'negative control: identical input tiles do not imply identical allowed seam domains'}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    name = f'd4_d3c{c}{side}_{cand}_transfer_rejection'
    (folder / (name+'.json')).write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_transfer_tool_mismatch_count', name, [], report)


@pytest.mark.parametrize('c,side,colour,sx,sy,dx,dy', [
    (1, 'N', 'A', -1, -1, 14, 14),
    (2, 'N', 'B', 1, -1, 0, 14),
    (3, 'S', 'A', -1, 1, 14, 0),
])
def test_target_domain_repaired_synthesis(tmp_path, c, side, colour, sx, sy, dx, dy):
    from cultiv._outer import _four_d4_joint as joint
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    cand = f'g3o0k{colour}'
    dom = d4.augmented_domain(fs.seam_domain(3, c, side, cand, 'D3'), 'D4b', include_rho=True)
    model = joint.JointModel(dom, require_strip_x_coverage=True, precheck_z_pairs=True, backend='finite_domain')
    counts = transfer.seed_isometry_constraints(json.loads(source.read_text()), built, model,
                                                lambda x, y: (sx*y+dx, sy*x+dy), minimum_distance=15)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    result = model.solve(timeout_seconds=180, minimum_distance=15, iterations=100,
                         checkpoint=folder / f'd4_d3c{c}{side}_isometry_seed_search.json')
    _metrics.record('four_d4_transfer_tool_mismatch_count', f'd4_d3c{c}{side}_isometry_seed_search', [],
                    {'imported_cuts': counts, 'result': result})
