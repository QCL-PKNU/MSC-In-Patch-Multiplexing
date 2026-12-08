"""Use an actual three-centre Z check in a complete known-distance d3 seam."""
import json
import os
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import _metrics, _four_seam as fs, _four_d4_algebra as algebra
from cultiv._outer import _four_three_ancilla as three, _four_three_ancilla_z as zd
from cultiv._outer import _four_three_ancilla_local as local, _four_three_ancilla_realisation as realisation
from cultiv._outer._four_three_ancilla_fixed import verify
from cultiv._outer._four_d4_repair_search_test import rebuild


def test_real_selected_three_Z_distance_and_complete_round():
    good=rebuild(3,0,'W','g3o0kB')
    base=dict(good['dom'],capacity=4,three_ancilla_diagnostic=True,three_primitives=[])
    paths=three.enumerate_primitives(base,data=good['code'].data)
    chosen=None
    for p in paths:
        matches=[j for j in good['selected'] if base['zc'][j].support==p.support]
        if not matches:continue
        dom=zd.augment_z(base,[p])
        selected=[j for j in good['selected'] if j!=matches[0]]+[dom['three_z_start']]
        zrows=[dom['zc'][j] for j in selected]
        ar=algebra.tcms_algebra(dom['pw'],dom['nw'],fs.used_strip(dom,zrows),zrows)
        fixed=[{'tile':t,'centres':(() if t.measure is None else (fs._k(t.measure),)),
                'kind':'unchanged'} for t in good['fixed_x']]
        try:
            concrete=local.certify_selected(dom,selected,good['xrows']+fixed,ar)
        except ValueError:
            continue
        chosen=(p,dom,selected,concrete);break
    assert chosen is not None,'no legal three-Z replacement found for the independent control'
    p,dom,selected,concrete=chosen
    checked=verify(dom,selected,good['xrows'])
    assert checked['status']=='static_distance_candidate'
    assert {b:r['value'] for b,r in checked['distances'].items()}=={'X':32,'Z':15}
    physical=realisation.realise(dict(good,dom=dom,selected=selected,code=concrete['code']))
    assert physical['ok'],{k:v for k,v in physical.items() if k!='rc'}
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'three_Z_actual_d3_round.stim').write_text(str(physical['rc']['circuit']))
    out={'status':'diagnostic control passed','selected_three_Z':{'path':p.path,'supports':p.supports},
         'fixed_check':checked,'whole_round':{k:v for k,v in physical.items() if k!='rc'},
         'manifest_digest':dom['three_z_manifest_digest'],'physical_acceptance':False,
         'common_layout_accepted':False,'adoption_authorized':False}
    (folder/'three_Z_actual_d3_control.json').write_text(json.dumps(out,indent=2)+'\n')
    _metrics.record('four_three_Z_actual_seam_control_mismatch_count','d3_actual_Z',[],out)
