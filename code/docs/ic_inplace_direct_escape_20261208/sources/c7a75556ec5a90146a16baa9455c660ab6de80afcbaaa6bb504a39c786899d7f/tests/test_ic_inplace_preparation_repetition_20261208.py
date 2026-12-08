"""Known Pauli resource protection; no physical Escape acceptance inferred."""
import json
import ic_corner_inclusive_20261126 as study
import cultiv._construction._anchored_graft as algebra
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,exact_graphlike_target_distance
from cultiv._construction._inplace_encoded_site_circuit import initialization_from_exterior_code
from cultiv._construction._inplace_preparation_repetition import candidate,protect_preparations
from cultiv._construction._inplace_transition_diagnostic import preparation_fault_screen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def worker(key):
    from ic_site_atlas_scip_20261126 import scip_milp
    study.configure();algebra.milp=scip_milp
    j=json.loads((OUT/'contract.json').read_text())['jobs'][key]['input'];d,D=j['d'],j['D'];A=study.allocation(D)
    if j['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
    row=dict(key=key,physical_accepted=False)
    try:
        g=make_encoded_site_graft(d,D,complex(*j['origin_xy']),A,reflected=j['reflected_allocation'],reuse_measurement_pair=False,preferred_contraction_basis='X',protect_input_channel=True)
        c=candidate(g);c.dcolor=d;c.dsurface=D
        init,info=initialization_from_exterior_code(g,c)
        g,init,info=protect_preparations(g,init,A,distance=d,D=D)
        c=candidate(g);c.dcolor=d;c.dsurface=D
        row.update(protection=info,distances={b:exact_graphlike_target_distance(g.final,b) for b in 'XZ'},
            preparation=[dict(xy=[q.real,q.imag],basis=b) for q,b in init.items()])
        row['screen']=preparation_fault_screen(c,init,input_data_errors=True)
        assert not row['screen']['undetected_preparation_logicals']
    except Exception as e:row['error']=repr(e)
    write(OUT/'prepared_repetition'/f'{key}.json',row)
    return row


def test_preparation_repetition():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:rows=list(pool.map(worker,['d3_D15_j0075','d5_D15_j0119']))
    assert len(rows)==2
