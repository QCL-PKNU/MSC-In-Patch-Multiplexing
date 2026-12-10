"""Alternative spaced d3 D15 layout, fresh direct-Escape/parallel audits.

Keep frozen historical layouts intact. Select from the existing directly
audited constructor witnesses, require one unused lattice site between IC
supports, retain the four original corners and fourfold rotational symmetry.
This is a finite witnessed layout, not a complete feasible-region theorem.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint
import stim

import ic_corner_inclusive_20261126 as study
import test_ic_edge_first_validation_20261207 as validation
import test_ic_edge_first_branches_20261207 as branches
from cultiv._construction._anchored_graft import SeamCheck
from cultiv._construction._surface_code import make_surface_code

ROOT = study.ROOT
OUT = ROOT / 'code/docs/ic_d3_d15_spaced_escape_20261209'
SOURCE = ROOT / 'code/docs/ic_corner_inclusive_20261126/d3_D15'


def read(path):
    return json.loads(path.read_text())


def support(site):
    return {complex(*q) for q in site['support_xy']}


def distance(a, b):
    return min(abs((p-q).real)+abs((p-q).imag) for p in support(a) for q in support(b))


def test_01_spaced_layout():
    study.configure()
    inventory = read(SOURCE / 'inventory.json')
    packing = read(SOURCE / 'packing.json')
    contract_path = ROOT / 'code/docs/ic_inplace_direct_escape_20261208/contract.json'
    frozen = read(contract_path)['layouts']['d3_D15']
    assert {tuple(q) for q in frozen['allocation']} == {tuple(q) for q in inventory['allocation_xy']}
    groups = {}
    standard_hardware = make_surface_code(15,15).used_set
    excluded = []
    evidence = {str(p.relative_to(ROOT)):study.sha(p) for p in
                (SOURCE/'inventory.json', SOURCE/'packing.json', contract_path, Path(__file__))}
    for job in packing['passed_jobs']:
        path = SOURCE / 'jobs' / f'{job:04d}.json'
        row = read(path)
        assert study.sha(path) == packing['job_evidence_sha256'][str(job)]
        assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
        assert all(row['audit']['single_faults'][k] == 0 for k in
                   ('misdecoded', 'undetected', 'opposite_observable_collisions'))
        circuit = stim.Circuit(path.with_suffix('.stim').read_text())
        assert study.atlas.cmp.digest(circuit) == row['circuit_sha256']
        evidence[str(path.relative_to(ROOT))] = study.sha(path)
        evidence[str(path.with_suffix('.stim').relative_to(ROOT))] = study.sha(path.with_suffix('.stim'))
        orbit = sorted([s for s in inventory['sites'] if s['job'] == job], key=lambda s:s['turn'])
        assert len(orbit) == 4 and not any(s['reflected'] for s in orbit)
        used = {complex(*q[:2]) for q in circuit.get_final_qubit_coordinates().values()}
        # Existing corner extensions are allowed. Do not extend that exception
        # to newly chosen edge/interior ICs or their Escape implementations.
        if job != 1 and not used <= standard_hardware:
            excluded.append(dict(job=job,reason='noncorner circuit needs nonstandard physical sites',
                                 extra_xy=study.atlas.cmp.xy(used-standard_hardware)))
            continue
        if all(distance(a,b) >= 2 for i,a in enumerate(orbit) for b in orbit[i+1:]):
            groups[job] = orbit
    keys = sorted(groups)
    constraints = []
    for i, ja in enumerate(keys):
        for j in range(i+1, len(keys)):
            jb = keys[j]
            if any(distance(a,b)<2 for a in groups[ja] for b in groups[jb]):
                r = np.zeros(len(keys)); r[i]=r[j]=1; constraints.append(r)
    matrix = np.array(constraints)
    lower = np.zeros(len(keys)); lower[keys.index(1)] = 1
    result = study.atlas.single_thread_milp(-np.ones(len(keys)), integrality=np.ones(len(keys)),
        bounds=Bounds(lower,1), constraints=LinearConstraint(matrix,0,1),
        options=dict(time_limit=60,mip_rel_gap=0))
    assert result.success and result.x is not None
    n = int(round(sum(result.x)))
    # Among maximum-cardinality solutions, retain the previously verified
    # near-corner edge orbit (old sites 12..15) when it fits, then prefer edges.
    objective = np.array([-100 if j==28 else -1 if groups[j][0]['location_class']=='edge' else 0 for j in keys],dtype=float)
    tie = study.atlas.single_thread_milp(objective,integrality=np.ones(len(keys)),
        bounds=Bounds(lower,1),constraints=LinearConstraint(np.vstack([matrix,np.ones(len(keys))]),
            np.r_[np.zeros(len(matrix)),n],np.r_[np.ones(len(matrix)),n]),
        options=dict(time_limit=60,mip_rel_gap=0))
    assert tie.success
    chosen = [j for j,x in zip(keys,tie.x) if x>.5]
    chosen.sort(key=lambda j:(j!=1, groups[j][0]['location_class']!='edge', j))
    selected = [dict(s) for j in chosen for s in groups[j]]
    assert len(selected)==4*n
    minimum = min(distance(a,b) for i,a in enumerate(selected) for b in selected[i+1:])
    assert minimum >= 2
    counts = dict(Counter(s['location_class'] for s in selected))
    layout = dict(d=3,D=15,allocation_xy=inventory['allocation_xy'],
        layout=dict(N=len(selected),selected=selected,**counts),
        rule='Four original corners; C4 symmetry; minimum pairwise IC data+ancilla Manhattan distance >= 2; select among 96 saved direct-Escape witnesses.',
        minimum_support_manhattan_distance=minimum,
        clearance_interpretation='No occupied nearest-neighbour pair belongs to different ICs; at least one unused hardware-lattice site separates closest supports.',
        canonical_jobs=chosen,candidate_frames=packing['validated_positions'],
        noncorner_circuits_confined_to_standard_surface_hardware=True,
        excluded_noncorner_jobs=excluded,eligible_canonical_orbits=keys,
        optimal_within_restricted_orbit_pool=True,unrestricted_maximum_claimed=False,
        solver_status=int(result.status),source_sha256=evidence,
        old_frozen_layout_changed=False,hardware_changed=False,new_measurement_structure=False)
    study.atlas.write(OUT/'layouts/d3_D15.json',layout)
    print('Spaced layout:',len(selected),counts,'jobs',chosen,'minimum Manhattan distance',minimum)


def restore(base, recipe):
    checks = [SeamCheck(r['basis'],frozenset(complex(*q) for q in r['data']),
                       tuple(complex(*q) for q in r['ancillas'])) for r in recipe['selected']]
    return replace(base,added=checks)


def test_02_fresh_canonical_audits():
    study.configure()
    layout = read(OUT/'layouts/d3_D15.json')
    A = study.allocation(15)
    for job in layout['canonical_jobs']:
        path = SOURCE/'jobs'/f'{job:04d}.json'
        old = read(path)
        circuit = stim.Circuit(path.with_suffix('.stim').read_text())
        assert study.atlas.cmp.digest(circuit) == old['circuit_sha256']
        e, initial, final = validation.saved_example(old,circuit)
        assert e.required_qubits <= A
        stages = {}
        construction = old['construction']
        if 'first_recipe' in construction:
            base = study.atlas.make_base(3,15,complex(*old['origin_xy']),A)
            first = restore(base,construction['first_recipe'])
            stages['first_graft'] = first.diagnose()
            if 'third_recipe' in construction:
                third = restore(study.atlas.three_base(15,complex(*old['origin_xy']),A),construction['third_recipe'])
                stages['third_interface'] = third.diagnose()
                last = study.atlas.complete_three_boundary_ablation(third)
            else:
                last = study.atlas.ablate_reference_graft(first)
            stages['final'] = last.diagnose()
            assert all(s['anticommuting_pairs']==0 and s['encoded_qubits']==1 for s in stages.values())
        else:
            stages['baseline'] = dict(kind=construction['baseline_kind'],saved_direct_reference=True)
        audit = study.atlas.audit(e,initial,final)
        row = dict(old, audit=audit,passed=audit['passed'],completed=True,
                   fresh_static_stages=stages,
                   source_job=str(path.relative_to(ROOT)),source_job_sha256=study.sha(path),
                   source_circuit_sha256=study.sha(path.with_suffix('.stim')),
                   status='validated' if audit['passed'] else 'single_fault_audit_failed',
                   selected_protocol='previous_direct_graft')
        out = OUT/'validation/d3_D15/jobs'/path.name
        study.atlas.write(out,row)
        if row['passed']:
            shutil.copyfile(path.with_suffix('.stim'),out.with_suffix('.stim'))
        print('Canonical',job,'fresh direct audit',row['passed'],audit['single_faults'],flush=True)


def test_03_parallel_ic_million(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    validation.test_parallel_ic_million(3,15)


def test_04_every_winner_branch(monkeypatch):
    monkeypatch.setattr(validation,'LAYOUTS',OUT/'layouts')
    monkeypatch.setattr(validation,'OUT',OUT/'validation')
    branches.test_all_winners_in_full_parallel_layout(3,15)

