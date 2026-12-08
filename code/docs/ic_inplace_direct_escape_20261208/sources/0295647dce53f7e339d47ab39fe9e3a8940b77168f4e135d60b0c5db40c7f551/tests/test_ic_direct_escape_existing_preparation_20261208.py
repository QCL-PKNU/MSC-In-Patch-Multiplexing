"""Choose different roots of the SAME exterior repetition protection scheme."""
import json

import pytest

from test_ic_direct_escape_completion_20261208 import PREVIOUS, preparation_fault_pairs
from test_ic_direct_escape_existing_structure_20261208 import OUT, save

COVERS = {
    'swap_d292': (10+2j,10-2j,12-4j),
    'logical_pairs': (10+2j,10-2j,13-3j),
}


def prepare_alternate_roots(key, variant):
    import ic_corner_inclusive_20261126 as study
    import cultiv._construction._anchored_graft as algebra
    from ic_site_atlas_scip_20261126 import scip_milp
    from cultiv._construction._inplace_encoded_site import make_encoded_site_graft
    from cultiv._construction._inplace_preparation_completion import protect_preparation_roots
    from cultiv._construction._inplace_surface_ablation import pad_shared_data_domain
    from test_ic_inplace_compact_preparation_20261208 import search_compact
    study.configure();algebra.milp=scip_milp
    assert key == 'd5_D15_j0119'
    j=json.loads((PREVIOUS/'contract.json').read_text())['jobs'][key]['input']
    d,D=j['d'],j['D'];A=study.allocation(D)
    if j['reflected_allocation']:
        A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    base=make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,
        reflected=j['reflected_allocation'],reuse_measurement_pair=False,
        preferred_contraction_basis='X',protect_input_channel=True)
    best,_=search_compact(base);assert best is not None
    _,init,_=best
    g,init,protection=protect_preparation_roots(base,init,A,roots=COVERS[variant],distance=d,D=D)
    assert protection['added_data']==16, 'Keep the existing protection resource count.'
    g,distances=pad_shared_data_domain(g,A,D)
    for step in g.padding:
        q=complex(*step['extra_xy'])
        if q not in init:
            init[q]='Z' if step['lengthened_error_basis']=='X' else 'X'
    screen,_,_=preparation_fault_pairs(g,init,d,D)
    assert screen['undetected']==screen['collision_pairs']==0
    assert all(distances[b]['distance']==D and distances[b]['exact'] for b in 'XZ')
    row=dict(case=key,variant=variant,preparation_screen_passed=True,physical_accepted=False,
             protection=protection,screen=screen,distances=distances,
             measurement_family='unchanged two-ancilla flagged parity')
    save(OUT/variant/key/'preparation.json',row)
    return j,A,g,init,row


@pytest.mark.parametrize('variant',list(COVERS))
def test_alternate_preparation(variant):
    prepare_alternate_roots('d5_D15_j0119',variant)


@pytest.mark.parametrize('variant',list(COVERS))
def test_alternate_physical(variant):
    from test_ic_direct_escape_existing_structure_20261208 import run_candidate
    run_candidate('d5_D15_j0119',f'{variant}_syndrome_root',
        preparation_factory=lambda key:prepare_alternate_roots(key,variant),
        routing_options=dict(syndrome_root_only=True))
