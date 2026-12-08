import json
import os
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_local as local
from cultiv._outer import _four_seam as fs
from cultiv._outer import _metrics


def test_local_flux_obstruction_and_recovery():
    p, n, s, t = (0, 0), (4, 0), (1, 0), (2, 0)
    def code(name, q):
        return ci.Code(name, (q,), (), ci.pauli([(q, 'X')]), ci.pauli([(q, 'Z')]))
    znew = [ci.Tile(ci.pauli((q, 'Z') for q in row), centre)
            for row, centre in [((p, s, t), (0, 3)), ((n, s, t), (4, 3))]]
    dom = {'pw': code('P', p), 'nw': code('N', n), 'strip': [s, t], 'capacity': 2,
           'zc': znew, 'xc': [], 'd4_primitives': [], 'anc': [(0, 3), (4, 3), (2, 3)],
           'centres_of': [((0, 3),), ((4, 3),)]}
    missing = local.localise(dom, [0, 1])
    assert missing['status'] == 'local_span_obstruction' and missing['missing_x_rank'] == 1
    x = ci.Tile(ci.pauli([(s, 'X'), (t, 'X')]), (2, 3))
    found = local.localise(dict(dom, xc=[x]), [0, 1])
    assert found['ok'] and found['same_group'] and found['split']['restored']
    exact = local.certify_selected(dict(dom, xc=[x]), [0, 1], found['selected_x'], found['algebra'])
    assert exact['same_group'] and exact['split']['restored']
    # The same support at an actual data site is not a legal ancilla.
    invalid = local.localise(dict(dom, xc=[ci.Tile(x.pauli, s)]), [0, 1])
    assert invalid['status'] == 'local_span_obstruction'


def test_actual_algebraic_candidate_locality(tmp_path):
    path = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g2o0kA_algebraic_candidate_20261118.json'
    candidate = json.loads(path.read_text())
    dom = d4.augmented_domain(fs.seam_domain(3, 0, 'W', 'g2o0kA', 'D3'), 'D4b', include_rho=True)
    assert fs.domain_digest(dom) == candidate['domain_digest']
    selected = candidate['selected']
    alg = d4.Algebra(dom)
    assert alg.roles_ok(selected) and alg.r_a(selected) and not alg.r_b_bad(selected)
    result = local.localise(dom, selected)
    report = {k: v for k, v in result.items() if k not in ('code', 'selected_x', 'fixed_x', 'algebra')}
    if result['ok']:
        report['code'] = ci.code_json(result['code'])
        report['x_generators'] = [{'tile': ci.pj(c['tile'].pauli), 'centres': c['centres'], 'kind': c['kind']}
                                  for c in result['selected_x']]
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_actual_locality.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_localization_tool_mismatch_count', 'd4_actual_locality', [], report)
