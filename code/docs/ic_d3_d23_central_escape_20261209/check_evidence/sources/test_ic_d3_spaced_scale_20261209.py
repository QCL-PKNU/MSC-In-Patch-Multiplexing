"""D19/D23 extension of the spaced d3 direct-Escape layout experiment.

Keep all historical layouts/evidence. Use the existing measurement structure,
fixed per-D hardware, original corners, C4 symmetry and full IC-support gap.
Only exact existing direct-to-D witnesses enter this finite packing search;
each selected circuit and every new parallel winner branch is re-audited.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint
import stim

import test_ic_d3_d15_spaced_escape_20261209 as previous
import test_ic_edge_first_validation_20261207 as validation
import test_ic_edge_first_branches_20261207 as branches
from cultiv._construction._surface_code import make_surface_code

study = previous.study
ROOT = study.ROOT
OUT = ROOT/'code/docs/ic_d3_spaced_scale_20261209'
CASES = [19,23]


def source(D):
    return ROOT/f'code/docs/ic_corner_inclusive_20261126/d3_D{D}'


def layout_path(D):
    return OUT/f'layouts/d3_D{D}.json'


def read(path):
    return previous.read(path)


def check_hashes(hashes):
    assert all(study.sha(ROOT/p)==digest for p,digest in hashes.items())


@pytest.mark.parametrize('D',CASES)
def test_01_layout(D):
    study.configure()
    folder=source(D)
    inventory=read(folder/'inventory.json');packing=read(folder/'packing.json')
    contract_path=ROOT/'code/docs/ic_inplace_direct_escape_20261208/contract.json'
    frozen=read(contract_path)['layouts'][f'd3_D{D}']
    A=study.allocation(D);standard=make_surface_code(D,D).used_set
    assert A=={complex(*q) for q in inventory['allocation_xy']}=={complex(*q) for q in frozen['allocation']}
    inputs=[folder/'inventory.json',folder/'packing.json',contract_path,Path(__file__),Path(previous.__file__)]
    hashes={str(p.relative_to(ROOT)):study.sha(p) for p in inputs}
    groups={};excluded=[]
    for job in packing['passed_jobs']:
        jp=folder/'jobs'/f'{job:04d}.json';cp=jp.with_suffix('.stim')
        row=read(jp);c=stim.Circuit(cp.read_text())
        assert study.sha(jp)==packing['job_evidence_sha256'][str(job)]
        assert study.atlas.cmp.digest(c)==row['circuit_sha256']
        assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
        assert all(row['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
        hashes[str(jp.relative_to(ROOT))]=study.sha(jp);hashes[str(cp.relative_to(ROOT))]=study.sha(cp)
        orbit=sorted([s for s in inventory['sites'] if s['job']==job],key=lambda s:s['turn'])
        assert len(orbit)==4 and not any(s['reflected'] for s in orbit)
        used={complex(*q[:2]) for q in c.get_final_qubit_coordinates().values()}
        assert used<=A
        if job!=1 and not used<=standard:
            excluded.append(dict(job=job,reason='noncorner circuit needs nonstandard physical sites',
                                 extra_xy=study.atlas.cmp.xy(used-standard)))
            continue
        if not all(previous.distance(a,b)>=2 for a,b in combinations(orbit,2)):
            excluded.append(dict(job=job,reason='rotations violate IC support gap'))
            continue
        groups[job]=orbit
    keys=sorted(groups);n=len(keys)
    distances={(i,j):min(previous.distance(a,b) for a in groups[keys[i]] for b in groups[keys[j]])
               for i,j in combinations(range(n),2)}
    rows=[]
    for (i,j),distance in distances.items():
        if distance<2:
            r=np.zeros(n);r[i]=r[j]=1;rows.append(r)
    matrix=np.array(rows).reshape((-1,n))
    lower=np.zeros(n);lower[keys.index(1)]=1
    solver=study.atlas.single_thread_milp
    result=solver(-np.ones(n),integrality=np.ones(n),bounds=Bounds(lower,1),
        constraints=LinearConstraint(matrix,0,1),options=dict(time_limit=60,mip_rel_gap=0))
    assert result.success
    count=int(round(sum(result.x)))
    edge=np.array([groups[j][0]['location_class']=='edge' for j in keys],dtype=float)
    # Among maximum-cardinality layouts, balance edge and interior orbit counts.
    # Then penalize nearby selected orbit pairs to spread the ICs through D.
    available_pairs=[(i,j) for (i,j),dist in distances.items() if dist>=2]
    size=n+len(available_pairs)
    augmented=[];lo=[];hi=[]
    for row in matrix:
        augmented.append(np.r_[row,np.zeros(size-n)]);lo.append(0);hi.append(1)
    augmented.append(np.r_[np.ones(n),np.zeros(size-n)]);lo.append(count);hi.append(count)
    edge_index=len(augmented)
    augmented.append(np.r_[edge,np.zeros(size-n)]);lo.append(0);hi.append(0)
    objective=np.zeros(size)
    for k,(i,j) in enumerate(available_pairs,start=n):
        r=np.zeros(size);r[i]=r[j]=1;r[k]=-1
        augmented.append(r);lo.append(-np.inf);hi.append(1)
        objective[k]=1000/distances[i,j]**2
    # Fixed deterministic secondary cost after pair separation.
    objective[:n]=np.arange(n)*1e-4
    balanced=None;chosen_edges=None
    for ecount in sorted(range(1,count-1),key=lambda e:(abs(e-(count-1-e)),-e)):
        lo[edge_index]=hi[edge_index]=ecount
        tied=solver(objective,integrality=np.ones(size),bounds=Bounds(np.r_[lower,np.zeros(size-n)],1),
                    constraints=LinearConstraint(np.array(augmented),lo,hi),
                    options=dict(time_limit=90,mip_rel_gap=0))
        if tied.success:
            balanced=tied;chosen_edges=ecount;break
        assert tied.status==2, tied.message
    assert balanced is not None,'No mixed layout at restricted maximum; inspect before choosing another objective.'
    selected_jobs=[j for j,x in zip(keys,balanced.x[:n]) if x>.5]
    selected_jobs.sort(key=lambda j:(j!=1,groups[j][0]['location_class']!='edge',j))
    selected=[dict(s) for j in selected_jobs for s in groups[j]]
    assert len(selected)==4*count
    counts={kind:sum(s['location_class']==kind for s in selected) for kind in ('corner','edge','interior')}
    assert counts['corner']==4 and counts['edge'] and counts['interior']
    minimum=min(previous.distance(a,b) for a,b in combinations(selected,2))
    assert minimum>=2
    check_hashes(hashes)
    record=dict(d=3,D=D,allocation_xy=inventory['allocation_xy'],layout=dict(N=len(selected),selected=selected,**counts),
        canonical_jobs=selected_jobs,candidate_frames=packing['validated_positions'],eligible_canonical_orbits=keys,
        excluded_jobs=excluded,minimum_support_manhattan_distance=minimum,
        rule='Same as spaced D15: original four corners, C4 symmetry, IC data+ancilla Manhattan separation >= 2, noncorner circuits on standard surface hardware; existing direct-to-fixed-D witnesses only.',
        tie_break='Balance edge/interior orbit counts at maximum size, then minimize inverse-square orbit proximity.',
        optimal_within_restricted_orbit_pool=True,unrestricted_maximum_claimed=False,
        cardinality_solver_status=int(result.status),balanced_solver_status=int(balanced.status),
        noncorner_circuits_confined_to_standard_surface_hardware=True,
        old_frozen_layout_changed=False,hardware_changed=False,new_measurement_structure=False,
        source_sha256=hashes)
    study.atlas.write(layout_path(D),record)
    print('D',D,'N',len(selected),'counts',counts,'jobs',selected_jobs,flush=True)


@pytest.mark.parametrize('D',CASES)
def test_02_fresh_canonical(D):
    study.configure()
    layout=read(layout_path(D));check_hashes(layout['source_sha256'])
    A=study.allocation(D);standard=make_surface_code(D,D).used_set
    for job in layout['canonical_jobs']:
        jp=source(D)/'jobs'/f'{job:04d}.json';old=read(jp)
        circuit=stim.Circuit(jp.with_suffix('.stim').read_text())
        assert study.atlas.cmp.digest(circuit)==old['circuit_sha256']
        e,initial,final=validation.saved_example(old,circuit)
        assert e.required_qubits<=A
        if job!=1:assert e.required_qubits<=standard
        construction=old['construction'];stages={}
        if 'first_recipe' in construction:
            first=previous.restore(study.atlas.make_base(3,D,complex(*old['origin_xy']),A),construction['first_recipe'])
            stages['first_graft']=first.diagnose()
            if 'third_recipe' in construction:
                third=previous.restore(study.atlas.three_base(D,complex(*old['origin_xy']),A),construction['third_recipe'])
                stages['third_interface']=third.diagnose()
                last=study.atlas.complete_three_boundary_ablation(third)
            else:
                last=study.atlas.ablate_reference_graft(first)
            stages['final']=last.diagnose()
            assert all(s['anticommuting_pairs']==0 and s['encoded_qubits']==1 for s in stages.values())
        else:
            from cultiv.direct_graft_escape import make_direct_graft_escape
            rebuilt=make_direct_graft_escape(kind=construction['baseline_kind'],dsurface=D)
            assert study.atlas.cmp.digest(rebuilt.circuit.flattened())==old['circuit_sha256']
            stages['baseline']=dict(kind=construction['baseline_kind'],rebuilt_circuit_matches=True)
            for name in ('grown','final'):
                if name in rebuilt.metadata:
                    stages[name]=rebuilt.metadata[name]
                    assert stages[name]['anticommuting_pairs']==0 and stages[name]['encoded_qubits']==1
        audit=study.atlas.audit(e,initial,final)
        row=dict(old,audit=audit,passed=audit['passed'],completed=True,fresh_static_stages=stages,
                 source_job=str(jp.relative_to(ROOT)),source_job_sha256=study.sha(jp),
                 source_circuit_sha256=study.sha(jp.with_suffix('.stim')),
                 status='validated' if audit['passed'] else 'single_fault_audit_failed',
                 selected_protocol='previous_direct_graft')
        out=OUT/f'validation/d3_D{D}/jobs'/jp.name
        study.atlas.write(out,row)
        if row['passed']:shutil.copyfile(jp.with_suffix('.stim'),out.with_suffix('.stim'))
        print('D',D,'job',job,'passed',row['passed'],audit['single_faults'],flush=True)
    check_hashes(layout['source_sha256'])


@pytest.mark.parametrize('D',CASES)
def test_03_parallel_ic_million(D,monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    validation.test_parallel_ic_million(3,D)


@pytest.mark.parametrize('D',CASES)
def test_04_every_winner(D,monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    branches.test_all_winners_in_full_parallel_layout(3,D)
