"""Controls for physical Z extension and semantic evidence regeneration."""
import copy
import json
import os
from pathlib import Path
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import _metrics, _four_seam as fs, _four_three_ancilla as three
from cultiv._outer import _four_three_ancilla_z as zd
from cultiv._outer._four_three_ancilla_z_search import ThreeZModel
from cultiv._outer._four_three_ancilla_cuts import import_conditions
from cultiv._outer._four_d4_repair_search_test import rebuild


def test_Z_manifest_geometry_records_and_legacy_distance_control():
    good = rebuild(3,0,'W','g3o0kB')
    base = dict(good['dom'],capacity=4,three_ancilla_diagnostic=True,three_primitives=[])
    # Real allowed sites and supports; extension is present but disabled for
    # the independent known-good control below.
    primitives = three.enumerate_primitives(base)
    extra = primitives[:4]
    dom = zd.augment_z(base,extra)
    assert dom['zc'][:dom['three_z_start']] == base['zc']
    for j in range(dom['three_z_start'],len(dom['zc'])):
        result = zd.validate_selected(dom,[j],circuits=True)
        assert result['selected_three_Z'][0]['instrument']['ok']
        assert result['selected_three_Z'][0]['measurements']==3
    for fault in ('centres','primitive','row','capacity','prefix'):
        bad = copy.deepcopy(dom)
        if fault=='centres':bad['centres_of'][-1]=bad['centres_of'][-1][:2]
        if fault=='primitive':bad['three_z_primitives']=tuple(reversed(bad['three_z_primitives']))
        if fault=='row':bad['zc'][-1]=bad['zc'][0]
        if fault=='capacity':bad['capacity']=5
        if fault=='prefix':bad['zc'][0]=bad['zc'][1]
        with pytest.raises(ValueError):zd.validate_domain(bad)
    with pytest.raises(ValueError):zd.validate_selected(dom,[dom['three_z_start']]*2)
    bad=copy.deepcopy(dom)
    j=next(j for j in good['selected'] if j>=dom['d4_start'])
    bad['centres_of'][j]=bad['centres_of'][j][:1]
    bad['three_z_manifest_digest']=zd.manifest_digest(bad)
    with pytest.raises(ValueError,match='physical mapping'):
        zd.validate_selected(bad,good['selected'])

    model = ThreeZModel(dom)
    state = {'minimum_distance':15,'domain_digest':fs.domain_digest(base),
             'inputs_digest':ci._sha(json.dumps([ci.code_json(base[k]) for k in ('pw','nw')])),
             'R_b_witnesses':[model.logical_x_witness],
             'full_span_witnesses':[1<<i for i in range(4)],
             'distance_witnesses':[{'basis':'Z','support':[q]} for q in model.alg.pn[:4]]}
    before=len(model.boolean.solver.assertions())
    with pytest.raises(ValueError):import_conditions(model,state,source_domain=base)
    assert len(model.boolean.solver.assertions())==before
    bad=dict(state,inputs_digest='corrupt')
    with pytest.raises(ValueError):import_conditions(model,bad,source_domain=base,append_only_z=True)
    assert len(model.boolean.solver.assertions())==before
    transfer=import_conditions(model,state,source_domain=base,append_only_z=True)
    assert transfer['copied_solver_clauses']==0 and transfer['append_only_Z']
    for j,v in enumerate(model.boolean.selected):model.boolean.solver.add(v == (j in good['selected']))
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    result=model.solve(timeout_seconds=30,iterations=4,minimum_distance=15,checkpoint=folder/'Z_extension_control.json')
    assert result['status']=='static_distance_candidate'
    assert {b:r['value'] for b,r in result['distances'].items()}=={'X':32,'Z':15}
    assert not result['physical_acceptance']
    _metrics.record('four_three_Z_control_mismatch_count','d3_original_rows',[],result)
