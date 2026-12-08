"""All four complete maximum-retry programs, independent frames and exact packing."""
import hashlib
import json
import os
from pathlib import Path
import stim
from cultiv._outer import REPO_ROOT, _metrics, _cost
from cultiv._outer import _four_d4_retry_packing as api
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_anchor_test import FAMILY_CHECKS
from cultiv._outer._four_d4_retry6_transport_test import RETRY_CHECKS
from cultiv._outer._four_d4_retry6_transport_test import test_actual_retry_six_signed_transport as signed_transport
from cultiv._outer._four_d4_post_audit_test import circuit_layers


def test_all_four_complete_maximum_retry_packing(tmp_path):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    def progress(stage):
        (folder/'retry6_full_packing_progress.json').write_text(json.dumps({'stage':stage})+'\n')
    units, profiles, evidence = {}, {}, {}
    for case in CASES:
        c,side,*_ = case
        name = f'd3c{c}{side}'
        signed_transport(tmp_path,*case)
        frame_path = folder/f'{name}_retry6_signed_transport.json'
        frame = json.loads(frame_path.read_text())
        source = REPO_ROOT/f'.collab/checks/{FAMILY_CHECKS[c]}/pytest-outer-diagnostic'
        family_path = source/f'{name}_complete_retry_family.json'
        six = json.loads(family_path.read_text())['programs'][6]
        assert frame['equivalent'] and frame['fresh_actual_prefix_verified']
        assert frame['program_digest'] == six['program_digest']
        assert frame['output_frame'] == six['output_frame']
        raw = (source/f'{name}_retry6_noisy.stim').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == six['noisy_program_digest']
        circuit = stim.Circuit(raw.decode()); del raw
        assert hashlib.sha256(str(circuit.without_noise()).encode()).hexdigest() == six['program_digest']
        body_path = REPO_ROOT/f'.collab/checks/{RETRY_CHECKS[c]}/pytest-outer-diagnostic/d4_actual_body_records.json'
        body = json.loads(body_path.read_text())
        assert body['program_sha256'] == six['program_digest']
        units[name] = {'circuit':circuit,'positions':{i:tuple(q) for q,i in body['q2i']},
                       'output_frame':frame['output_frame'],'proof':six}
        profiles[name] = _cost.independent_activation(circuit_layers(circuit))
        evidence[name] = {'family_check':FAMILY_CHECKS[c],'independent_full_check':RETRY_CHECKS[c],
            'family_sha256':hashlib.sha256(family_path.read_bytes()).hexdigest(),
            'signed_frame_sha256':hashlib.sha256(frame_path.read_bytes()).hexdigest(),
            'body_sha256':hashlib.sha256(body_path.read_bytes()).hexdigest()}
        progress('loaded and independently bound '+name)
    placements = {name:{'translation':(52*(i%2),52*(i//2)),'start_tick':(0,3,7,10)[i]}
                  for i,name in enumerate(sorted(units))}
    progress('packing and exact operation/frame projection')
    packed = api.pack_programs(units,placements=placements)
    ledger = packed['activation_ledger']
    for name,profile in profiles.items():
        start = placements[name]['start_tick']
        tail = ledger['n_layers']-start-len(profile)
        assert ledger['per_unit'][name]['activated_per_layer'] == [0]*start+profile+[profile[-1]]*tail
    text = str(packed['circuit'])
    (folder/'four_retry6_packed.stim').write_text(text)
    (folder/'four_retry6_output_frames.json').write_text(json.dumps(packed['output_frames'],indent=2)+'\n')
    report = dict(packed['report'],evidence=evidence,
        packed_sha256=hashlib.sha256(text.encode()).hexdigest(),
        all_four_actual_signed_input_body_output_bound=True,independent_activation_equal=True)
    (folder/'four_retry6_full_packing.json').write_text(json.dumps(report,indent=2)+'\n')
    progress('complete')
    _metrics.record('four_d4_retry6_full_packing_mismatch_count','four_k6',[],report)
