"""Resolve capacity for a concrete new-Z candidate with complete local span."""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_d4 as d4
from cultiv._outer import _four_three_ancilla_z as zd, _four_three_ancilla_local as local
from cultiv._outer import _four_three_ancilla_realisation as physical
from cultiv._outer._four_three_ancilla_fixed import verify
from cultiv._outer._four_three_ancilla_z_first_test import rebuild_d5_Z_first_domain


def test_d5_three_Z_complete_local_span_capacity():
    path=REPO_ROOT/'.collab/checks/20261119-085312-175270/pytest-outer-diagnostic/d5_Z_first.json'
    source=json.loads(path.read_text())
    dom=rebuild_d5_Z_first_domain()
    assert dom['three_z_manifest_digest']==source['manifest_digest']
    selected=source['history'][-1]['selected']
    alg=d4.Algebra(dom)
    assert alg.roles_ok(selected) and alg.r_a(selected) and not alg.r_b_bad(selected)
    primitives=zd.validate_selected(dom,selected,circuits=True)
    assert len(primitives['selected_three_Z'])==1
    folder=Path(os.environ['COLLAB_METRICS_FILE']).parent
    out={'source':str(path.relative_to(REPO_ROOT)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'manifest_digest':dom['three_z_manifest_digest'],'selected':selected,
         'three_Z_instruments':primitives,'physical_acceptance':False,'adoption_authorized':False,
         'stage':'exact local capacity search'}
    def save():
        (folder/'d5_three_Z_capacity_completion.json').write_text(json.dumps(out,indent=2)+'\n')
    save()
    complete=local.localise(dom,selected,timeout_seconds=15,iterations=1000)
    out['locality']={k:v for k,v in complete.items() if k not in ('code','selected_x','fixed_x','algebra')}
    if complete.get('ok'):
        checked=verify(dom,selected,complete['selected_x'])
        out['fixed_verification']=checked
        if checked['status']=='static_distance_candidate':
            built={'dom':dom,'code':complete['code'],'selected':selected,'xrows':complete['selected_x'],
                   'fixed_x':complete['fixed_x'],'fixed_z':[t for c in (dom['pw'],dom['nw']) for t in c.tiles if t.basis=='Z'],
                   'strip':complete['strip'],'algebra':complete['algebra']}
            result=physical.realise(built)
            out['physical_round']={k:v for k,v in result.items() if k!='rc'}
            if 'rc' in result:(folder/'d5_three_Z_actual_round.stim').write_text(str(result['rc']['circuit']))
    out['stage']='bounded exact capacity diagnosis finished';save()
    _metrics.record('four_three_Z_capacity_tool_mismatch_count','d5_complete_span',[],out)
