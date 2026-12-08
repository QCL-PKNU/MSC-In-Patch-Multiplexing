"""Z-first concrete diagnosis; exact independent locality and distance judges.

This avoids building every possible physical-X Boolean expression up front.
Only a concrete independently rejected assignment is excluded. An unresolved
local completion is never a reason to exclude that assignment.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _metrics, _four_d4 as d4, _four_seam as fs
from cultiv._outer import _four_d4_sat as sat, _four_d4_algebra as algebra
from cultiv._outer import _four_three_ancilla as three, _four_three_ancilla_z as zd
from cultiv._outer import _four_three_ancilla_local as local, _four_d4_repair_search as repair
from cultiv._outer._four_three_ancilla_fixed import verify


def test_d5_Z_first_concrete_diagnosis():
    path=REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed=json.loads(path.read_text())
    base=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    assert fs.domain_digest(base)==seed['domain_digest']
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    base=dict(base,capacity=4,three_ancilla_diagnostic=True)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    out={'scope':'Z-first bounded concrete diagnosis, no full-domain impossibility claim',
         'physical_acceptance':False,'adoption_authorized':False,'history':[],
         'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    def save(stage):
        out['stage']=stage
        (folder/'d5_Z_first.json').write_text(json.dumps(out,indent=2)+'\n')
    save('enumerating')
    all_paths=three.enumerate_primitives(base)
    base['three_primitives']=all_paths
    # Include actual independently witnessed short-error sites, so candidate
    # ordering does not concentrate solely on the graft or on maximum weight.
    anchor=set(base['graft_data'])|{(.5,-1.5),(-3.5,3.5),(-2.5,3.5),(-2.5,1.5),(-2.5,2.5)}
    near=lambda q:min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for g in anchor)<=2
    old={t.support for t in base['zc']}
    pool=[p for p in all_paths if p.support not in old and len(p.support)>=2
          and any(near(q) for q in p.support)]
    # Several centre choices per novel support, deterministic finite subset.
    groups={}
    for p in pool:groups.setdefault(p.support,[]).append(p)
    supports=sorted(groups,key=lambda s:(min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for q in s for g in anchor),len(s),sorted(s)))
    extra=[groups[s][i] for i in range(2) for s in supports if i<len(groups[s])][:1024]
    dom=zd.augment_z(base,extra)
    alg=d4.Algebra(dom);b=sat.BooleanModel(alg,coefficient_selection=False,backend='finite_domain')
    full_basis=ci.gf2_nullspace(alg.u+[alg.t],len(alg.pn))
    for w in seed.get('R_b_witnesses',[]):
        assert all(not (w&u).bit_count()%2 for u in alg.u+[alg.t])
        b.add_witness(w)
    logical_x=(sum(1<<alg.pidx[q] for q,_ in dom['pw'].logical_x)
               ^sum(1<<alg.pidx[q] for q,_ in dom['nw'].logical_x))
    if logical_x not in b.witnesses:
        b.add_witness(logical_x)
    b.solver.add(b.z3.Or(*b.selected[dom['three_z_start']:]))
    frozen=0
    for j,tile in enumerate(dom['zc'][:dom['three_z_start']]):
        if not any(near(q) for q in tile.support | set(dom['centres_of'][j])):
            b.solver.add(b.selected[j] == (j in selected));frozen+=1
    preferences=[(v,j in selected) for j,v in enumerate(b.selected)]
    reused=repair.BudgetSolver(b);b.solver=reused
    out.update(original_Z_rows=dom['three_z_start'],new_Z_paths=len(extra),X_paths=len(all_paths),
               manifest_digest=dom['three_z_manifest_digest'],frozen_original_rows=frozen,
               anchors=sorted(anchor),R_b_initial_conditions=len(b.witnesses),R_b_full_basis_size=len(full_basis))
    save('concrete search')
    stop=False
    for budget in (4,12):
        reused.activate(repair.change_bound(b,preferences,budget))
        for iteration in range(16):
            sel,info=b.solve(45)
            row={'budget':budget,'iteration':iteration,'solver':info,'selected':sel}
            out['history'].append(row);save('concrete search')
            if sel is None:break
            assert alg.roles_ok(sel) and alg.r_a(sel)
            bad=alg.r_b_bad(sel)
            if bad:
                added=[]
                for item in bad:
                    vector=0
                    for j in item:vector ^= alg.b[j]
                    if any((w&vector).bit_count()%2 for w in b.witnesses):continue
                    w=next(w for w in full_basis if (w&vector).bit_count()%2)
                    b.add_witness(w);added.append(w)
                assert added
                row['independent_R_b_rejection']=bad
                row['R_b_conditions_added']=added
                save('exact R_b refinement')
                continue
            zd.validate_selected(dom,sel)
            row['selected_three_Z']=sum(j>=dom['three_z_start'] for j in sel)
            complete=local.localise(dom,sel,timeout_seconds=15,iterations=200)
            row['locality']={k:complete.get(k) for k in ('status','missing_x_rank','n_candidates','rank_all_local','dim_x')}
            if complete.get('ok'):
                fixed=verify(dom,sel,complete['selected_x'])
                row['fixed_verification']=fixed
                row['three_Z_instruments']=zd.validate_selected(dom,sel,circuits=True)
                if fixed['status']!='rejected_distance':
                    out['candidate_status']=fixed['status'];stop=True;save('candidate requires further verification');break
            elif complete['status'] not in ('local_span_obstruction','fixed_ancilla_conflict'):
                row['not_excluded_reason']='local completion unresolved';stop=True;save('unresolved completion');break
            # Exact whole-assignment rejection only; no generalized cut inferred
            # from an arbitrary X subset, no old-domain clause reused.
            terms=[b.z3.Not(v) if j in sel else v for j,v in enumerate(b.selected)]
            b.solver.add(b.z3.Or(*terms));row['exact_assignment_excluded']=True
            save('concrete search')
        if stop:break
    save('bounded diagnosis finished')
    _metrics.record('four_three_Z_first_tool_mismatch_count','d5',[],out)


def rebuild_d5_Z_first_domain():
    """Deterministically rebuild the complete bound diagnostic domain."""
    path=REPO_ROOT/'.collab/checks/20261118-224117-827964/pytest-outer-diagnostic/d5_resume_candidate.json'
    seed=json.loads(path.read_text())
    base=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    assert fs.domain_digest(base)==seed['domain_digest']
    selected=next(h['selected'] for h in reversed(seed['history']) if h['solver']['status']=='sat')
    base=dict(base,capacity=4,three_ancilla_diagnostic=True)
    all_paths=three.enumerate_primitives(base)
    base['three_primitives']=all_paths
    # Include actual independently witnessed short-error sites, so candidate
    # ordering does not concentrate solely on the graft or on maximum weight.
    anchor=set(base['graft_data'])|{(.5,-1.5),(-3.5,3.5),(-2.5,3.5),(-2.5,1.5),(-2.5,2.5)}
    near=lambda q:min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for g in anchor)<=2
    old={t.support for t in base['zc']}
    pool=[p for p in all_paths if p.support not in old and len(p.support)>=2
          and any(near(q) for q in p.support)]
    # Several centre choices per novel support, deterministic finite subset.
    groups={}
    for p in pool:groups.setdefault(p.support,[]).append(p)
    supports=sorted(groups,key=lambda s:(min(max(abs(q[0]-g[0]),abs(q[1]-g[1])) for q in s for g in anchor),len(s),sorted(s)))
    extra=[groups[s][i] for i in range(2) for s in supports if i<len(groups[s])][:1024]
    dom=zd.augment_z(base,extra)
    return dom
