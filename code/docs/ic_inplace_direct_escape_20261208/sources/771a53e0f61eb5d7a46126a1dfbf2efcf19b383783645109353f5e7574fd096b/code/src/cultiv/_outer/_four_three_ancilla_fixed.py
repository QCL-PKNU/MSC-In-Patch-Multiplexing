"""Exact fixed-candidate verification, without constructing a synthesis SAT model.

Uses the original domain algebra, concrete-locality/full-span/split judge and
exact distance oracles. A static candidate is never physical adoption.
"""
import hashlib
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs, _four_geometry as fg
from cultiv._outer import _four_d4 as d4, _four_d4_algebra as algebra, _four_three_ancilla_local as local

SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify(dom, selected, xrows, *, minimum_distance=15):
    if dom.get('three_ancilla_diagnostic') is not True:
        raise ValueError('three-ancilla diagnosis marker required')
    if minimum_distance != 15:
        raise ValueError('approved minimum distance is 15')
    if type(minimum_distance) is not int or minimum_distance<1:
        raise ValueError('positive minimum distance required')
    if len(selected)!=len(set(selected)) or any(type(j) is not int or not 0<=j<len(dom['zc']) for j in selected):
        raise ValueError('invalid selected Z indices')
    selected=sorted(selected)
    alg=d4.Algebra(dom)
    if not alg.roles_ok(selected) or not alg.r_a(selected) or alg.r_b_bad(selected):
        raise ValueError('fixed selection fails original Z algebra or roles')
    rows=[dom['zc'][j] for j in selected]
    ar=algebra.tcms_algebra(dom['pw'],dom['nw'],fs.used_strip(dom,rows),rows)
    if not ar['direct_decision'] or not ar['l1_agrees'] or not ar['e_complement_pair']:
        raise ValueError('fixed selection fails independent merged-code decision')
    deformed=dict(ar['deformations'])
    fixed=[t for code in (dom['pw'],dom['nw']) for t in code.tiles if t.basis=='X' and t not in deformed]
    concrete=list(xrows)+[{'tile':t,'centres':(() if t.measure is None else (fs._k(t.measure),)),
                         'kind':'unchanged'} for t in fixed]
    checked=local.certify_selected(dom,selected,concrete,ar)
    distances=ci.code_distances(checked['code'],brute=False,stim_cross=False)
    rejected=[]
    for basis in ('Z','X'):
        row=distances[basis]
        if row['status']!='exact':
            split=fg.split_distance(checked['code'],basis,max_hyper=8,max_defects=16)
            if split['status']=='exact' and split['value']>=minimum_distance:
                row=distances[basis]=split
            else:
                row=distances[basis]=dict(fg.milp_distance(checked['code'],basis,time_limit=30),split=split)
        upper=row.get('upper_bound',row.get('value'))
        if upper is not None and upper<minimum_distance:
            support=[ci.qk(q) for q in row['witness']]
            if not ci.verify_logical_witness(checked['code'],basis,support)['ok']:
                raise ValueError('distance oracle supplied an invalid logical witness')
            rejected.append({'basis':basis,'support':support,'weight':len(support)})
            break
    status=('rejected_distance' if rejected else 'static_distance_candidate' if all(
            r['status']=='exact' and r['value']>=minimum_distance for r in distances.values())
            else 'local_candidate_distance_unresolved')
    loads={}
    for t in fixed+[t for code in (dom['pw'],dom['nw']) for t in code.tiles if t.basis=='Z']:
        if t.measure is not None:
            q=fs._k(t.measure);loads[q]=loads.get(q,0)+1
    for centres in [dom['centres_of'][j] for j in selected]+[r['centres'] for r in checked['selected_x']]:
        for q in centres:loads[q]=loads.get(q,0)+1
    return {'status':status,'physical_acceptance':False,'minimum_distance':minimum_distance,
        'domain_digest':fs.domain_digest(dom),'selected':selected,'code':ci.code_json(checked['code']),
        'selected_x':[{'pauli':ci.pj(r['tile'].pauli),'centres':r['centres'],'kind':r['kind']} for r in checked['selected_x']],
        'distances':distances,'distance_rejected':rejected,'same_group':checked['same_group'],'split':checked['split'],
        'three_ancilla_diagnostic':True,'adoption_authorized':False,
        'three_primitive_rows':[{'path':r['primitive'].path,'supports':r['primitive'].supports}
            for r in checked['selected_x'] if r['kind']=='three_ancilla_diagnostic'],
        'source_sha256':SOURCE_SHA256,'capacity':dom['capacity'],'maximum_sequential_checks':max(loads.values()),
        'over_capacity_two':[[q,n] for q,n in sorted(loads.items()) if n>2]}
