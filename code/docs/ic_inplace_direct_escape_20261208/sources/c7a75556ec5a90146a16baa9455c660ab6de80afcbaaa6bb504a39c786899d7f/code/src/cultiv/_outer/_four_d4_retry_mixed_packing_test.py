"""Four heterogeneous batches cover every remaining full k2..5 program type."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from cultiv._outer import REPO_ROOT, _metrics, _cost
from cultiv._outer import _four_d4_retry_packing as api
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_test import load_family
from cultiv._outer._four_d4_retry_family_anchor_test import FAMILY_CHECKS
from cultiv._outer._four_d4_post_audit_test import circuit_layers


@pytest.mark.parametrize('batch',range(4))
def test_mixed_complete_retry_packing(batch):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    def progress(stage):
        (folder/f'mixed_retry{batch}_progress.json').write_text(json.dumps({'stage':stage})+'\n')
    units, profiles, evidence = {}, {}, {}
    for case in CASES:
        c,side,*_ = case
        k = 2+(c+batch)%4
        name = f'd3c{c}{side}k{k}'
        family = load_family(case)
        built = family.compile(k)
        source = REPO_ROOT/f'.collab/checks/{FAMILY_CHECKS[c]}/pytest-outer-diagnostic/d3c{c}{side}_complete_retry_family.json'
        known = json.loads(source.read_text())['programs'][k]
        circuit = built['circuit']
        assert hashlib.sha256(str(circuit).encode()).hexdigest() == known['noisy_program_digest']
        assert hashlib.sha256(str(circuit.without_noise()).encode()).hexdigest() == known['program_digest']
        assert built['output_frame'] == known['output_frame']
        units[name] = built
        profiles[name] = _cost.independent_activation(circuit_layers(circuit))
        evidence[name] = {'case':[3,c,side,k],'family_check':FAMILY_CHECKS[c],
            'family_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'program_digest':known['program_digest'],'noisy_program_digest':known['noisy_program_digest']}
        del family
        progress('loaded '+name)
    placements = {name:{'translation':(52*(i%2),52*(i//2)),'start_tick':(1,4,9,13)[i]}
                  for i,name in enumerate(sorted(units))}
    progress('packing and exact operation/frame projection')
    packed = api.pack_programs(units,placements=placements)
    ledger = packed['activation_ledger']
    for name,profile in profiles.items():
        start = placements[name]['start_tick']
        tail = ledger['n_layers']-start-len(profile)
        assert ledger['per_unit'][name]['activated_per_layer'] == [0]*start+profile+[profile[-1]]*tail
    text = str(packed['circuit'])
    (folder/f'mixed_retry{batch}_packed.stim').write_text(text)
    (folder/f'mixed_retry{batch}_output_frames.json').write_text(json.dumps(packed['output_frames'],indent=2)+'\n')
    report = dict(packed['report'],batch=batch,evidence=evidence,
        packed_sha256=hashlib.sha256(text.encode()).hexdigest(),independent_activation_equal=True,
        signed_prefix_evidence_join='separate fresh k2..5 certificates required',
        scope='heterogeneous complete k2..5 noisy programs, all internal/external operations and padding reservations')
    (folder/f'mixed_retry{batch}_full_packing.json').write_text(json.dumps(report,indent=2)+'\n')
    progress('complete')
    _metrics.record('four_d4_mixed_retry_full_packing_mismatch_count',f'batch{batch}',[],report)
