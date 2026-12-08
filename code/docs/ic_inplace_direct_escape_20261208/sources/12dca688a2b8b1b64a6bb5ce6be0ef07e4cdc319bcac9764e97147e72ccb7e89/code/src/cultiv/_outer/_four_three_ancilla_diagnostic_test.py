"""Concrete fixed-Z diagnosis at unchanged d5/common coordinates; no adoption."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_algebra as algebra, _four_d4_local as original
from cultiv._outer import _four_three_ancilla as three, _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_fixed import verify
from cultiv._outer._four_d4_repair_search_test import rebuild


def augment(dom, selected):
    znew = [dom['zc'][j] for j in selected]
    ar = algebra.tcms_algebra(dom['pw'],dom['nw'],fs.used_strip(dom,znew),znew)
    assert ar['direct_decision'] and ar['l1_agrees']
    deformed = dict(ar['deformations'])
    loads = {}
    for code in (dom['pw'],dom['nw']):
        for t in code.tiles:
            if (t.basis == 'Z' or t not in deformed) and t.measure is not None:
                q = fs._k(t.measure); loads[q] = loads.get(q,0)+1
    for j in selected:
        for q in dom['centres_of'][j]: loads[q] = loads.get(q,0)+1
    primitives = three.enumerate_primitives(dom,data=ar['code'].data,loads=loads)
    return dict(dom,three_ancilla_diagnostic=True,three_primitives=primitives)


def test_three_local_judge_preserves_known_code_and_rejects_undeclared_geometry():
    built = rebuild(3,0,'W','g3o0kB')
    dom = dict(built['dom'],three_ancilla_diagnostic=True,three_primitives=[])
    result = verify(dom,built['selected'],built['xrows'])
    assert result['status'] == 'static_distance_candidate'
    assert {b:r['value'] for b,r in result['distances'].items()} == {'X':32,'Z':15}
    with pytest.raises(ValueError,match='span'):
        verify(dom,built['selected'],built['xrows'][:-1])
    rows = [dict(r) for r in built['xrows']]
    rows[0]['kind'] = 'three_ancilla_diagnostic'
    with pytest.raises(ValueError,match='declared local'):
        verify(dom,built['selected'],rows)
    with pytest.raises(ValueError,match='marker'):
        verify(built['dom'],built['selected'],built['xrows'])
    with pytest.raises(ValueError,match='approved minimum'):
        verify(dom,built['selected'],built['xrows'],minimum_distance=3)


@pytest.mark.parametrize('case',['d5','common'])
def test_three_ancilla_fixed_z_diagnosis(case):
    if case == 'd5':
        d,c,side,colour = 5,0,'W','B'
        source = '20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    else:
        d,c,side,colour = 3,2,'N','A'
        source = '20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
    path = REPO_ROOT/'.collab/checks'/source
    seed = json.loads(path.read_text())
    base = d4.augmented_domain(fs.seam_domain(d,c,side,f'g3o0k{colour}','D3'),'D4b',include_rho=True)
    assert seed['domain_digest'] == fs.domain_digest(base)
    selected = next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    results = []
    for capacity in (2,4):
        dom = dict(base,capacity=capacity)
        baseline = original.localise(dom,selected)
        assert baseline['status'] == 'local_span_obstruction'
        dom = augment(dom,selected)
        result = local.localise(dom,selected,timeout_seconds=30,iterations=200)
        row = {'capacity':capacity,'enumerated_three_primitives':len(dom['three_primitives']),
               'baseline':baseline, 'result':{k:v for k,v in result.items() if k not in
               ('code','selected_x','fixed_x','algebra','strip')}, 'selected_Z_unchanged':True}
        if result['ok']:
            checked = verify(dom,selected,result['selected_x'])
            row['fixed_verification'] = checked
            # Each selected three-ancilla instrument must itself be exact.
            instruments = []
            for r in result['selected_x']:
                if r['kind'] != 'three_ancilla_diagnostic': continue
                p = r['primitive']
                built = p.circuit(basis='X',strip=result['strip'],
                    region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                    live_data=result['code'].data)
                exact = three.verify_primitive(built)
                assert exact['ok']
                instruments.append({'path':p.path,'supports':p.supports,'report':exact})
            row['selected_three_instruments'] = instruments
        results.append(row)
        out = {'scope':'three-ancilla fixed-Z diagnosis only','case':case,'selected':selected,
               'source':source,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'primitive_source_sha256':three.SOURCE_SHA256,'local_source_sha256':local.SOURCE_SHA256,
               'physical_acceptance':False,'adoption_authorized':False,'results':results}
        (folder/f'{case}_three_ancilla_fixed_z.json').write_text(json.dumps(out,indent=2)+'\n')
        print(case,capacity,row['enumerated_three_primitives'],row['result'],flush=True)
    _metrics.record('four_three_ancilla_fixed_z_tool_mismatch_count',case,[],out)
