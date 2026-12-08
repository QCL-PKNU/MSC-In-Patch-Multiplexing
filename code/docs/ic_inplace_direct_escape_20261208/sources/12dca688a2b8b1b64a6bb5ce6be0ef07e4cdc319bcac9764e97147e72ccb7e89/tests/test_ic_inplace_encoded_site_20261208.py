"""New in-place encoded-site graft: static code and port controls first."""
import pytest
from cultiv._construction._inplace_encoded_site import color_ablation,boundary_ports,initial_ports,code_rank
from cultiv._construction._positioned_escape import SiteFrame
from test_ic_inplace_direct_escape_20261208 import OUT,write,traceback


@pytest.mark.parametrize('d',[3,5])
def test_color_ablation_ports(d):
    row=dict(d=d,scientific_task_complete=False)
    try:
        initial,final=color_ablation(d,SiteFrame())
        row.update(initial=code_rank(initial),final=code_rank(final))
        fp=boundary_ports(final)
        ip=initial_ports(initial,fp)
        row.update(final_ports={b:[[[q.real,q.imag] for q in p] for p in ports] for b,ports in fp.items()},
            initial_ports={b:[[[q.real,q.imag] for q in p] for p in ports] for b,ports in ip.items()},passed=True)
        assert row['initial']['k']==1
        assert row['final']['k']=={3:1,5:2}[d]
    except Exception as ex:
        row.update(passed=False,error=repr(ex),traceback=traceback.format_exc())
        raise
    finally:write(OUT/f'encoded_site/color_ports_d{d}.json',row)


def test_all_frozen_noncorner_static_grafts():
    from cultiv._construction._inplace_encoded_site import make_encoded_site_graft
    from test_ic_inplace_direct_escape_20261208 import json,study
    contract=json.loads((OUT/'contract.json').read_text())
    rows=[]
    for key,entry in contract['jobs'].items():
        job=entry['input']
        if job['location_class']=='corner':continue
        d,D=job['d'],job['D'];A=study.allocation(D)
        if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
        row=dict(key=key,input=job,selected_sites=entry['selected_sites'],passed=False);rows.append(row)
        try:
            g=make_encoded_site_graft(d,D,complex(*job['origin_xy']),A,reflected=job['reflected_allocation'])
            row.update(grown=code_rank(g.grown),final=code_rank(g.final),
                anchor_xy=[g.anchor.real,g.anchor.imag],classical_cellulation_operations=g.history,
                max_grown_weight=max(len(t.data_set) for t in g.grown.tiles),
                max_final_weight=max(len(t.data_set) for t in g.final.tiles),
                passed=True,physical_circuit_validated=False)
        except Exception as ex:row.update(error=repr(ex),traceback=traceback.format_exc())
        write(OUT/'encoded_site/static_all.json',dict(rows=rows,completed=len(rows),
            static_passed=sum(r['passed'] for r in rows),scientific_task_complete=False))
    assert all(r['passed'] for r in rows),[(r['key'],r.get('error')) for r in rows if not r['passed']]


@pytest.mark.parametrize('d',[3,5])
def test_reference_graph_distance(d):
    from cultiv._construction._escape_stage import make_post_escape_matchable_code
    from cultiv._construction._inplace_encoded_site import exact_graphlike_target_distance
    code=make_post_escape_matchable_code(dcolor=d,dsurface=15)
    distances={b:exact_graphlike_target_distance(code,b) for b in 'XZ'}
    write(OUT/f'encoded_site/original_distance_d{d}.json',distances)
    assert all(v['distance']==15 for v in distances.values())


def test_representative_encoded_site_distances():
    from cultiv._construction._inplace_encoded_site import make_encoded_site_graft,exact_graphlike_target_distance
    from test_ic_inplace_direct_escape_20261208 import json,study
    c=json.loads((OUT/'contract.json').read_text());rows=[]
    for key in ['d3_D15_j0075','d3_D15_j0425','d5_D15_j0280','d5_D15_j0119']:
        job=c['jobs'][key]['input'];d,D=job['d'],job['D'];A=study.allocation(D)
        if job['reflected_allocation']:A=frozenset(D-1+(q-(D-1)).conjugate() for q in A)
        g=make_encoded_site_graft(d,D,complex(*job['origin_xy']),A,reflected=job['reflected_allocation'])
        distances={b:exact_graphlike_target_distance(g.final,b) for b in 'XZ'}
        rows.append(dict(key=key,distances=distances,scientific_task_complete=False))
        write(OUT/'encoded_site/representative_distances.json',rows)
