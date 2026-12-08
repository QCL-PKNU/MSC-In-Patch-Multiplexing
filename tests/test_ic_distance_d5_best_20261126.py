"""Maximize the expanded d5 candidate family, audit selected types, then sample."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from cultiv import ic_distance_comparison as cmp
from cultiv.ic_operational_comparison import load_candidate,build_candidate,candidate_isometry
from test_ic_distance_graft_audit_20261126 import audit_candidate
from test_ic_distance_d5_operational_20261126 import run_experiment

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def options_for(recipes,D,excluded):
    available=cmp.existing_allocation(D)
    options=[];skipped=[]
    for name,recipe in recipes.items():
        if name in excluded:continue
        try:
            c,f,_=load_candidate(recipe,D,diagnose_reference_auxiliary_logical=True)
            required=set(c.data)|c.fixed.used_set|f.fixed.used_set
            required.update(q for t in c.added for q in t.ancillas)
            support={c.frame(q) for q in cmp.footprint(5)}
            required|=support
            for reflected in (False,True):
                for turn in range(4):
                    def transform(q):
                        z=q-(D-1)
                        return D-1+1j**turn*(z.conjugate() if reflected else z)
                    if not {transform(q) for q in required}<=available:continue
                    options.append(dict(name=name,turn=turn,reflected=reflected,
                        support={transform(q) for q in support}))
        except Exception as ex:skipped.append(dict(name=name,error=repr(ex)))
    return options,skipped


def pack(options,D):
    available=cmp.existing_allocation(D)
    qi={q:i for i,q in enumerate(sorted(available,key=cmp.order))}
    rr=[];cc=[]
    for j,o in enumerate(options):
        for q in o['support']:rr.append(qi[q]);cc.append(j)
    a=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(qi),len(options))).tocsc()
    result=milp(-np.ones(len(options)),integrality=np.ones(len(options)),
        bounds=Bounds(0,1),constraints=LinearConstraint(a,0,1),options={'time_limit':60})
    assert result.success
    ids=np.flatnonzero(result.x>.5).tolist()
    assert (a[:,ids].sum(axis=1)<=1).all()
    return ids


@pytest.mark.parametrize('D',[15,19,23])
def test_expanded_d5_family(D):
    run_expanded_family(D)


def run_expanded_family(D,*,larger=False):
    extended=json.loads((OUT/'d5_extended_graft_search.json').read_text())
    summaries=json.loads((OUT/'d5_extended_audit_summary.json').read_text())
    assert len(extended)==len(summaries)==6
    original=json.loads((OUT/'d5_same_hardware_graft_search.json').read_text())[0]
    recipes={'d5_first_graft':original}
    recipes.update({f'd5_extended_{r["recipe_index"]}':extended[r['recipe_index']]
                    for r in summaries if r['passed']})
    if larger:
        large=json.loads((OUT/'d5_larger_hardware_graft_search.json').read_text())
        assert len(large)>=(3 if D==19 else 6)
        recipes.update({f'd5_large_{i}':r for i,r in enumerate(large)
            if r['D']<=D and r.get('eligible_for_circuit_audit')})
    excluded={};canonicals={};audits={}
    while True:
        options,skipped=options_for(recipes,D,excluded)
        selected=pack(options,D)
        changed=False
        for name in dict.fromkeys(options[j]['name'] for j in selected):
            if name in canonicals:continue
            path=OUT/('d5_first_graft_audit.json' if name=='d5_first_graft' and D==15
                      else f'{name}_D{D}_audit.json')
            try:
                base,_,_=build_candidate(recipes[name],D,diagnose_reference_auxiliary_logical=True)
                circuit_digest=hashlib.sha256(str(base.circuit.flattened()).encode()).hexdigest()
                audit=json.loads(path.read_text()) if path.exists() else {}
                if audit.get('circuit_sha256')!=circuit_digest:
                    audit=audit_candidate(recipes[name],D,name)
                assert audit['physical_and_single_fault_gates_passed']
                assert audit['complete_channel']['quantum_channel_preserved']
                assert circuit_digest==audit['circuit_sha256']
                canonicals[name]=base;audits[name]=str(path.relative_to(ROOT))
            except Exception as ex:
                excluded[name]=repr(ex);changed=True
        if not changed:break
    examples=[candidate_isometry(canonicals[options[j]['name']],
        turn=options[j]['turn'],reflected=options[j]['reflected']) for j in selected]
    assert all(e.required_qubits<=cmp.existing_allocation(D) for e in examples)
    packing=dict(candidate_base_count=len(recipes),contained_candidates=len(options),
        maximum_in_this_family=len(selected),optimal=True,
        global_maximum_proven=False,
        proof='MILP cardinality upper bound over candidate geometry equals the cardinality of fully audited selected circuits',
        selected=selected,candidates=[dict(**{k:v for k,v in o.items() if k!='support'},
            support=cmp.xy(o['support'])) for o in options],
        rejected_circuit_types=excluded,geometry_rejections=skipped,audits=audits)
    packing_name=f'd5_D{D}_final_packing.json' if larger else f'd5_D{D}_expanded_packing.json'
    (OUT/packing_name).write_text(json.dumps(packing,indent=2)+'\n')
    stem=f'd5_D{D}_final_operational' if larger else f'd5_D{D}_best_operational'
    run_experiment(D,examples,packing,stem=stem,
        capacity_scope='exact maximum within expanded reference-local graft family, excluding rejected circuit types; not a global bound over arbitrary new Escape designs')

