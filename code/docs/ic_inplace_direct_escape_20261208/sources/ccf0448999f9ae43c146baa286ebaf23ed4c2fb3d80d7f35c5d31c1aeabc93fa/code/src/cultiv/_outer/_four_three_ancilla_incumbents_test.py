"""Evaluate all distinct recent concrete d5 incumbents under approved diagnosis.

Z rows and coordinates remain fixed in each case; no synthesis restrictions
are used to claim impossibility of the whole design family.
"""
import hashlib
import json
import os
from pathlib import Path
from cultiv._outer import REPO_ROOT, _metrics, _four_seam as fs
from cultiv._outer import _four_d4 as d4, _four_three_ancilla as three, _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_fixed import verify
from cultiv._outer._four_three_ancilla_diagnostic_test import augment


def test_recent_d5_incumbents_three_ancilla():
    sources = ['20261118-224117-827964', '20261118-231050-612608', '20261118-233657-958558']
    base = d4.augmented_domain(fs.seam_domain(5,0,'W','g3o0kB','D3'),'D4b',include_rho=True)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    seeds, seen, trials = [], set(), []
    for source in sources:
        path = REPO_ROOT/'.collab/checks'/source/'pytest-outer-diagnostic/d5_resume_candidate.json'
        state = json.loads(path.read_text())
        assert state['domain_digest'] == fs.domain_digest(base)
        seeds.append({'path':str(path.relative_to(REPO_ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        for h in state['history']:
            if h['solver']['status'] != 'sat': continue
            selected = tuple(sorted(h['selected']))
            if selected in seen: continue
            seen.add(selected)
            for capacity in (2,4):
                dom = augment(dict(base,capacity=capacity),selected)
                result = local.localise(dom,selected,timeout_seconds=30,iterations=200)
                row = {'source':source,'selected':selected,'capacity':capacity,
                       'enumerated_three_primitives':len(dom['three_primitives']),
                       'result':{k:v for k,v in result.items() if k not in
                                 ('code','selected_x','fixed_x','algebra','strip')}}
                if result['ok']:
                    row['fixed_verification'] = verify(dom,selected,result['selected_x'])
                    primitives = []
                    for r in result['selected_x']:
                        if r['kind'] != 'three_ancilla_diagnostic': continue
                        p = r['primitive']
                        exact = three.verify_primitive(p.circuit(basis='X',strip=result['strip'],
                            region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                            live_data=result['code'].data))
                        assert exact['ok']
                        primitives.append({'path':p.path,'supports':p.supports,'report':exact})
                    row['selected_three_instruments'] = primitives
                trials.append(row)
                out = {'scope':'recent fixed-Z incumbents, three-ancilla diagnosis only',
                       'unique_selections':len(seen),'source_files':seeds,'trials':trials,
                       'primitive_source_sha256':three.SOURCE_SHA256,'local_source_sha256':local.SOURCE_SHA256,
                       'physical_acceptance':False,'adoption_authorized':False}
                (folder/'d5_three_ancilla_incumbents.json').write_text(json.dumps(out,indent=2)+'\n')
                print(len(seen),capacity,result['status'],result.get('missing_x_rank'),flush=True)
    _metrics.record('four_three_ancilla_incumbents_tool_mismatch_count','d5_recent',[],out)
