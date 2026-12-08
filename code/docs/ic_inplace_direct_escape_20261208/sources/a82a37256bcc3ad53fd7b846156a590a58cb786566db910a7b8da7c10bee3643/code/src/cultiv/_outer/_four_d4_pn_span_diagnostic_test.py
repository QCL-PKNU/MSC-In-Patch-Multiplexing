"""Diagnose omitted input-stabilizer products in the same two-centre geometry.

No production domain, circuit, physical acceptance or adopted primitive is
changed. Only geometric rows and exact input/final stabilizer membership
are checked against a previously verified all-local obstruction witness.
"""
import itertools
import json
import os
from pathlib import Path
import pytest
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_algebra as algebra, _four_d4_local as local
from cultiv._construction import _common_interface as ci


@pytest.mark.parametrize('case', ['d5', 'common'])
def test_omitted_pn_only_x_products(tmp_path, case):
    if case == 'd5':
        d,c,side,colour = 5,0,'W','B'
        source = '20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    else:
        d,c,side,colour = 3,2,'N','A'
        source = '20261118-215337-613518/pytest-outer-diagnostic/common_span_budget24_step0.json'
    seed = json.loads((REPO_ROOT/'.collab/checks'/source).read_text())
    selected = next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    original = d4.augmented_domain(fs.seam_domain(d,c,side,f'g3o0k{colour}','D3'),'D4b',include_rho=True)
    assert seed['domain_digest'] == fs.domain_digest(original)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    history=[]
    for capacity in (2,4):
        dom=dict(original,capacity=capacity)
        missing=local.localise(dom,selected,timeout_seconds=30,iterations=100)
        assert missing['status']=='local_span_obstruction'
        w=missing['witness']
        order=list(map(tuple,w['coordinates']));idx={q:i for i,q in enumerate(order)}
        znew=[dom['zc'][j] for j in selected]
        strip=fs.used_strip(dom,znew)
        ar=algebra.tcms_algebra(dom['pw'],dom['nw'],strip,znew)
        target,_=fs._elim_combos([sum(1<<idx[q] for q,_ in t.pauli) for t in ar['code'].tiles if t.basis=='X'])
        inputs,_=fs._elim_combos([sum(1<<idx[q] for q,_ in t.pauli) for code in (dom['pw'],dom['nw']) for t in code.tiles if t.basis=='X'])
        deformed=dict(ar['deformations'])
        loads={}
        for code in (dom['pw'],dom['nw']):
            for t in code.tiles:
                if t.basis=='X' and t in deformed: continue
                if t.measure is not None: loads[fs._k(t.measure)]=loads.get(fs._k(t.measure),0)+1
        for j in selected:
            for q in dom['centres_of'][j]:loads[q]=loads.get(q,0)+1
        live=set(dom['pdata'])|set(dom['ndata'])
        anc=set(dom['strip'])|set(dom['prod'])
        rows=[];seen=set()
        for ab in sorted(q for q in anc if int(2*q[0])%2):
            for aa in sorted(set(fs._diag(ab))&anc):
                if {aa,ab}&set(order):continue
                if any(loads.get(q,0)>=(capacity if q in set(dom['anc']) else 1) for q in (aa,ab)):continue
                sa=sorted(set(fs._diag(ab))&live);sb=sorted(set(fs._diag(aa))&live)
                for na in range(1,len(sa)+1):
                    for nb in range(1,min(len(sb),6-na)+1):
                        for a,b in itertools.product(itertools.combinations(sa,na),itertools.combinations(sb,nb)):
                            p=d4.Primitive(ab,aa,a,b)
                            if p.support&p.ancillas or len(p.support)!=len(a)+len(b):continue
                            if not (p.support|p.ancillas) <= (set(dom['region'])|live):continue
                            mask=sum(1<<idx[q] for q in p.support)
                            if fs._reduce(inputs,mask)[0] or fs._reduce(target,mask)[0]:continue
                            p.validate(strip=strip,region=set(dom['region'])|live,live_data=live,retained_native=True)
                            key=(tuple(sorted(p.support)),tuple(sorted(p.ancillas)))
                            if key in seen:continue
                            seen.add(key)
                            rows.append({'support':sorted(p.support),'ancillas':sorted(p.ancillas),
                                'input_stabilizer':True,'final_stabilizer':True,
                                'hits_obstruction':bool((mask&w['annihilator']).bit_count()%2)})
        report={'capacity':capacity,'missing_X_rank':missing['missing_x_rank'],
                'eligible_PN_only_products':len(rows),'obstruction_hits':sum(r['hits_obstruction'] for r in rows),'rows':rows}
        history.append(report)
    out={'scope':'algebraic diagnosis of omitted PN-only input-stabilizer products; no circuit/domain change',
         'proposal_only':True,'production_acceptance':False,'adoption_authorized':False,'history':history}
    (folder/f'{case}_pn_only_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
    _metrics.record('four_d4_pn_span_diagnostic_mismatch_count',case,[],out)
