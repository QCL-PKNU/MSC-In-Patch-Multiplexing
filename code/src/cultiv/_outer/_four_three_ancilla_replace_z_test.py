"""Existing-Z replacement after removing a measured short logical error.

Only existing D4 Z rows and the approved three-ancilla X primitives are used.
"""
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_diagnostic_test import augment
from cultiv._outer._four_three_ancilla_fixed import verify


def capture(dom,selected):
    matrices=[]
    def observe(rows):
        rows=list(rows);matrices.append(rows);return fs._elim_combos(rows)
    proxy=SimpleNamespace(**dict(vars(fs),_elim_combos=observe))
    run=FunctionType(local.localise.__code__,dict(local.localise.__globals__,fs=proxy),
                     local.localise.__name__,local.localise.__defaults__,local.localise.__closure__)
    run.__kwdefaults__=local.localise.__kwdefaults__
    result=run(dom,selected,timeout_seconds=30,iterations=200)
    assert result['status']=='local_span_obstruction' and len(matrices)==2
    assert len(fs._elim_combos(matrices[0])[0])==result['dim_x']
    assert len(fs._elim_combos(matrices[1])[0])==result['rank_all_local']
    return result,matrices


def test_replace_existing_z_after_short_error_removal():
    path=REPO_ROOT/'.collab/checks/20261119-001614-496005/pytest-outer-diagnostic/d5_three_ancilla_remove_z.json'
    seed=json.loads(path.read_text())
    roots=[r for r in seed['trials'] if r.get('original_short_error_removed')]
    assert len(roots)==4
    base=d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    reports=[]
    for root in roots:
        selected=root['selected']
        for capacity in (2,4):
            dom=augment(dict(base,capacity=capacity),selected)
            result,matrices=capture(dom,selected)
            order=list(map(tuple,result['witness']['coordinates']));idx={q:i for i,q in enumerate(order)}
            target,full=matrices
            candidates=[]
            alg=d4.Algebra(dom)
            for j,tile in enumerate(dom['zc']):
                if j in selected or not tile.support<=set(order) or set(dom['centres_of'][j])&set(order):continue
                v=sum(1<<idx[q] for q in tile.support)
                if any((v&x).bit_count()%2 for x in full):continue
                if not any((v&x).bit_count()%2 for x in target):continue
                if not alg.roles_ok(selected+[j]):continue
                candidates.append(j)
            outcomes=[]
            for added in candidates:
                changed=selected+[added]
                trial_dom=augment(dict(base,capacity=capacity),changed)
                trial=local.localise(trial_dom,changed,timeout_seconds=30,iterations=200)
                row={'added_Z':added,'result':{k:v for k,v in trial.items() if k not in
                       ('code','selected_x','fixed_x','algebra','strip')}}
                if trial['ok']:
                    row['fixed_verification']=verify(trial_dom,changed,trial['selected_x'])
                outcomes.append(row)
            reports.append({'original_root':root['root_index'],'removed_Z':root['removed_Z'],
                            'selected_after_removal':selected,'capacity':capacity,
                            'eligible_existing_Z_replacements':len(candidates),'trials':outcomes})
            out={'scope':'existing-Z replacement, unchanged data sites, three-ancilla diagnosis only',
                 'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reports':reports,
                 'physical_acceptance':False,'adoption_authorized':False}
            (folder/'d5_three_ancilla_replace_z.json').write_text(json.dumps(out,indent=2)+'\n')
            print(root['removed_Z'],capacity,len(candidates),flush=True)
    _metrics.record('four_three_ancilla_z_replacement_tool_mismatch_count','d5_replace',[],out)
