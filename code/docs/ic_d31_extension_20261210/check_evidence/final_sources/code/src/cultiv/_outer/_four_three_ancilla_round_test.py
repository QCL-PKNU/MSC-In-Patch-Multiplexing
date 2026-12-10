"""Whole signed native-round controls with three-ancilla Z and X blocks."""
import copy
import stim
import pytest
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs, _four_geometry as fg, _metrics
from cultiv._outer import _four_three_ancilla as three, _four_three_ancilla_round as rounds


def test_actual_native_round_three_Z_X_and_all_auxiliary_signs():
    dom=fs.seam_domain(3,0,'W','g1o0kA','D3')
    free=set(dom['strip'])
    paths=three.enumerate_primitives(dict(dom,include_rho=True,capacity=4))
    p=next(p for p in paths if p.support<=free and len(p.support)==2)
    gp=fg.candidate_patch(3,0,0,0)
    wrapper,base=fs.adopted_gpad_round(3,0,gp)
    data=set(gp['code'].data)|p.support
    before=str(base['circuit'])
    composed=rounds.compose_round(base,[(p,'Z'),(p,'X')],data=data,strip=p.support,
                                 region=set(dom['region'])|set(dom['pdata']))
    assert str(base['circuit'])==before
    assert composed['rec_map']==base['rec_map']
    assert composed['circuit'].num_measurements==base['circuit'].num_measurements+6
    m=gp['code']
    full=ci.Code('Gpad+three_ZX',tuple(sorted(data)),
                m.tiles+tuple(ci.Tile(ci.pauli((q,b) for q in p.support),p.measure) for b in ('Z','X')),
                m.logical_x,m.logical_z,m.rect)
    hardware=fg.realisation(3,0,dict(gp,code=full),rc=composed)
    assert hardware['ok'],hardware['problems']
    result=rounds.compare_to_ideal(base,composed,data=data)
    assert result['ok'],result
    for target_record in range(base['circuit'].num_measurements,composed['circuit'].num_measurements):
        bad=copy.deepcopy(composed);circ=stim.Circuit();offset=0
        for inst in bad['circuit'].flattened():
            targets=inst.targets_copy()
            count=stim.Circuit(str(inst)).num_measurements
            if offset<=target_record<offset+count:
                assert inst.name in ('M','MX')
                index=target_record-offset
                targets[index]=stim.target_inv(targets[index].value)
            circ.append(inst.name,targets,inst.gate_args_copy());offset+=count
        bad['circuit']=circ
        assert not rounds.compare_to_ideal(base,bad,data=data)['ok']
    bad=copy.deepcopy(composed)
    bad['d4_blocks'][0]['record']=bad['d4_blocks'][1]['record']
    with pytest.raises(ValueError,match='record producer'):
        rounds.compare_to_ideal(base,bad,data=data)
    bad=copy.deepcopy(composed)
    bad['d4_blocks'][0]['auxiliary_records']=bad['d4_blocks'][0]['auxiliary_records'][:1]
    with pytest.raises(ValueError,match='record producer'):
        rounds.compare_to_ideal(base,bad,data=data)
    _metrics.record('four_three_Z_round_mismatch_count','native_composite',[],{
        'hardware':hardware,'instrument':result,'added_records':6,'sign_controls':6,
        'physical_acceptance':False,'scope':'native Gpad with free-strip Z/X checks; not an accepted seam'})
