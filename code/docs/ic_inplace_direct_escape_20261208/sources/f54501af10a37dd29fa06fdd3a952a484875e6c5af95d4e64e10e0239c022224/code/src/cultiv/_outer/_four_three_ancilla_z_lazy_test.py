"""Lazy conditions preserve actual selected-three-Z positive/negative cases."""
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_three_ancilla as three, _four_three_ancilla_z as zd
from cultiv._outer._four_d4_repair_search_test import rebuild
from cultiv._outer._four_three_ancilla_z_first_test import rebuild_d5_Z_first_domain
from cultiv._outer._four_three_ancilla_z_lazy import LazyThreeZModel


def test_lazy_actual_three_Z_positive_and_real_distance_one():
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    good=rebuild(3,0,'W','g3o0kB')
    ref=json.loads((REPO_ROOT/'.collab/checks/20261119-084631-244644/pytest-outer-diagnostic/three_Z_actual_d3_control.json').read_text())
    p=three.Primitive(tuple(map(tuple,ref['selected_three_Z']['path'])),
                      tuple(tuple(map(tuple,s)) for s in ref['selected_three_Z']['supports']))
    dom=zd.augment_z(dict(good['dom'],capacity=4,three_ancilla_diagnostic=True,three_primitives=[]),[p])
    replaced=next(j for j in good['selected'] if dom['zc'][j].support==p.support)
    selected=[j for j in good['selected'] if j!=replaced]+[dom['three_z_start']]
    model=LazyThreeZModel(dom)
    assert len(model.xselected.cache)==0
    for i in range(4):model.add_full_span_witness(1<<i)
    for j,v in enumerate(model.boolean.selected):model.boolean.solver.add(v == (j in selected))
    positive=model.solve(iterations=4,checkpoint=folder/'lazy_good_d3.json')
    assert positive['status']=='static_distance_candidate',positive['status']
    assert {b:r['value'] for b,r in positive['fixed_verification']['distances'].items()}=={'X':32,'Z':15}
    bad=json.loads((REPO_ROOT/'.collab/checks/20261119-085618-453974/pytest-outer-diagnostic/d5_three_Z_capacity_completion.json').read_text())
    dom=rebuild_d5_Z_first_domain();assert dom['three_z_manifest_digest']==bad['manifest_digest']
    model=LazyThreeZModel(dom);assert len(model.xselected.cache)==0
    for j,v in enumerate(model.boolean.selected):model.boolean.solver.add(v == (j in bad['selected']))
    result=model.solve(iterations=4,checkpoint=folder/'lazy_bad_d5.json')
    assert result['history'][0]['fixed_verification']['status']=='rejected_distance'
    assert result['history'][0]['fixed_verification']['distance_rejected'][0]['weight']==1
    assert result['status']!='static_distance_candidate'
    assert len(model.distance_witnesses)>=1
    _metrics.record('four_three_Z_lazy_control_mismatch_count','actual_Z_controls',[],{
        'good':positive['status'],'bad':result['status'],'physical_acceptance':False})
