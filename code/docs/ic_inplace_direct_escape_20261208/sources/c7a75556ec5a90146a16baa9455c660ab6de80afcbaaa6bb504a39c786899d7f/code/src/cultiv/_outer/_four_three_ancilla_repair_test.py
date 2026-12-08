"""Repair measured distance witnesses by removing one existing Z check.

This bounded diagnosis never moves sites, adds couplings, resets input data,
changes the distance threshold, or treats a search failure as impossibility.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._construction import _common_interface as ci
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_d4_algebra as algebra
from cultiv._outer import _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_diagnostic_test import augment
from cultiv._outer._four_three_ancilla_fixed import verify


def test_remove_existing_z_to_repair_short_logical_error():
    path = REPO_ROOT/'.collab/checks/20261119-001349-864970/pytest-outer-diagnostic/d5_three_ancilla_incumbents.json'
    seed = json.loads(path.read_text())
    roots = [r for r in seed['trials'] if r.get('fixed_verification',{}).get('status')=='rejected_distance']
    assert len(roots) == 6
    base = d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    alg = d4.Algebra(dict(base,capacity=4))
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    trials, seen = [], set()
    def save():
        out = {'scope':'one existing Z-check removal from six rejected three-ancilla incumbents',
               'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'physical_acceptance':False,'adoption_authorized':False,'trials':trials}
        (folder/'d5_three_ancilla_remove_z.json').write_text(json.dumps(out,indent=2)+'\n')
        return out
    for root_index, root in enumerate(roots):
        for removed in root['selected']:
            selected = tuple(j for j in root['selected'] if j != removed)
            if selected in seen: continue
            seen.add(selected)
            row = {'root_index':root_index,'removed_Z':removed}
            if not alg.r_a(selected):
                row['status']='fails_R_a';trials.append(row);continue
            assert alg.roles_ok(selected) and not alg.r_b_bad(selected)
            z = [base['zc'][j] for j in selected]
            ar = algebra.tcms_algebra(base['pw'],base['nw'],fs.used_strip(base,z),z)
            if not ar.get('direct_decision') or not ar.get('l1_agrees') or not ar.get('e_complement_pair'):
                row['status']='fails_exact_algebra';trials.append(row);continue
            old = root['fixed_verification']['distance_rejected'][0]
            support = list(map(tuple,old['support']))
            if set(support) <= set(ar['code'].data) and ci.verify_logical_witness(ar['code'],old['basis'],support)['ok']:
                row['status']='original_short_error_survives';trials.append(row);continue
            row['original_short_error_removed']=True
            distances = ci.code_distances(ar['code'],brute=False,stim_cross=False)
            short = next((b for b,r in distances.items() if r['status']=='exact' and r['value']<15),None)
            if short:
                row.update(status='another_exact_short_error',distance=distances[short],basis=short)
                trials.append(row);save();continue
            row['capacity_trials']=[]
            for capacity in (2,4):
                dom = augment(dict(base,capacity=capacity),selected)
                result = local.localise(dom,selected,timeout_seconds=30,iterations=200)
                item={'capacity':capacity,'result':{k:v for k,v in result.items() if k not in
                              ('code','selected_x','fixed_x','algebra','strip')}}
                if result['ok']:
                    item['fixed_verification']=verify(dom,selected,result['selected_x'])
                row['capacity_trials'].append(item)
            row['status']='local_and_distance_diagnosed';row['selected']=selected
            trials.append(row);save()
        save()
        print(root_index,len(trials),flush=True)
    out=save()
    _metrics.record('four_three_ancilla_z_removal_tool_mismatch_count','d5_repair',[],out)
