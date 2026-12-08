"""Positive reference controls for the quotient-based graft solver."""
from dataclasses import replace
import pytest
import gen
import ic_corner_inclusive_20261126 as study
from cultiv._construction._anchored_graft import AnchoredGraftCandidate,SeamCheck,input_channel_certificate
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._surface_code import make_surface_code
from cultiv._construction._regular_layout_graft import SURFACE_FLAGS
from cultiv._construction._regular_graft_guided import promote_reference
from cultiv._construction._direct_graft import make_direct_graft_round,ablate_reference_graft
from cultiv._construction._inplace_phase_matched_graft import make_phase_matched_base
import cultiv._construction._inplace_known_preparation_search as search
from test_ic_inplace_direct_escape_20261208 import OUT,write,time,traceback


@pytest.mark.parametrize('d',[3,5])
def test_original_positive_control(d):
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();search.milp=scip_milp
    grown=make_hybrid_color_surface_code(dcolor=d,dsurface=15,obs_location='right')
    fixed=[t for t in grown.tiles if t.flags&SURFACE_FLAGS]
    pool=[SeamCheck(t.basis,t.data_set,(t.measure_qubit,)) for t in grown.tiles if t.data_set and not t.flags&SURFACE_FLAGS]
    base=AnchoredGraftCandidate(make_surface_code(15,15),make_color_code(d,obs_location='all'),
        gen.StabilizerCode(stabilizers=fixed,logicals=grown.logicals),
        tuple(sorted(grown.data_set,key=lambda q:(q.real,q.imag))),[],pool,SiteFrame(),(),d,15)
    init={q:'Z' if q.imag<0 else 'X' for q in grown.data_set-base.initial.data_set}
    result,info=search.solve_known_preparation(base,init,time_limit=20)
    assert result is not None,info
    assert set(result.all_checks)=={(t.basis,t.data_set) for t in grown.tiles if t.data_set}
    result=promote_reference(result)
    raw=make_direct_graft_round(result)
    cert=input_channel_certificate(result,raw,initialization=init)
    assert cert['quantum_channel_preserved']
    write(OUT/f'known_preparation/control_d{d}.json',dict(search=info,actual_channel=cert,passed=True))


def test_phase_matched_d3_edge_known_preparation():
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();search.milp=scip_milp
    base=make_phase_matched_base(3,15,7+5j,study.allocation(15))
    init={q:'Z' if (q-base.frame.origin).imag<0 else 'X' for q in set(base.data)-base.initial.data_set}
    result,info=search.solve_known_preparation(base,init,time_limit=120,
        final_fixed_candidate=ablate_reference_graft(base))
    row=dict(search=info,scientific_task_complete=False)
    if result is not None:
        row['recipe']=study.atlas.recipe(result,init)
        raw=make_direct_graft_round(result)
        row['channel']=input_channel_certificate(result,raw,initialization=init)
        assert row['channel']['quantum_channel_preserved']
    write(OUT/'known_preparation/phase_matched_d3_D15_0075.json',row)
