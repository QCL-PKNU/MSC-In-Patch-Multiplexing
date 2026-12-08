"""Joint-check ancillas are reused so unused IC ancillas can become growth data."""
from test_ic_inplace_direct_escape_20261208 import OUT,write,study,json,traceback
from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,exact_graphlike_target_distance,code_rank


def test_reused_pair_contraction_distances():
    c=json.loads((OUT/'contract.json').read_text());rows=[]
    for key in ['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119']:
        job=c['jobs'][key]['input'];d,D=job['d'],job['D'];A=study.allocation(D)
        if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
        for basis in ['X','Z',None]:
            row=dict(key=key,preferred_classical_contraction_basis=basis,scientific_task_complete=False);rows.append(row)
            try:
                g=make_encoded_site_graft(d,D,complex(*job['origin_xy']),A,
                    reflected=job['reflected_allocation'],reuse_measurement_pair=True,preferred_contraction_basis=basis)
                row.update(distances={b:exact_graphlike_target_distance(g.final,b) for b in 'XZ'},
                    grown=code_rank(g.grown),final=code_rank(g.final),
                    classically_removed_sites=len(g.history))
            except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
            write(OUT/'encoded_site/reused_pair_distances.json',rows)
