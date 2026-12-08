import copy
import json
import os
from pathlib import Path

import pytest
import stim

from cultiv._outer import REPO_ROOT, _four_d4_body_context as context
from cultiv._outer import _four_d4_actual_records as actual_records


def test_actual_input_signs_bind_to_full_global_records(tmp_path):
    body = json.loads((context.BODY_ORIGIN/'d4_actual_body_records.json').read_text())
    program = json.loads((context.BODY_ORIGIN/'d4_body_audited_program.json').read_text())
    pn = stim.Circuit((context.BODY_ORIGIN/'actual_snapshot_0.stim').read_text())
    post = json.loads((REPO_ROOT/'.collab/checks/20261118-140039-258563/pytest-outer-diagnostic/d4_post_physical_projection.json').read_text())
    prefix = stim.Circuit((context.BODY_ORIGIN/'actual_prefix.stim').read_text())
    result = actual_records.global_record_map(pn, body, post, program, prefix_records=prefix.num_measurements)
    source = REPO_ROOT/'.collab/checks/20261118-142347-646084/pytest-outer-diagnostic/d4_actual_input_stabilizer_signs.json'
    signs = json.loads(source.read_text())
    assert signs['program_digest'] == program['program_digest'] and not signs['absent']
    rows = [dict(row, global_records=[result['record_map'][r] for r in row['pn_records']])
            for row in signs['verified_rows']]
    assert len(rows) == 449
    assert all(r < body['segments'][0]['records'][0] for row in rows for r in row['global_records'])
    with pytest.raises(ValueError, match='captured body'):
        actual_records.global_record_map(pn, body, post, program, prefix_records=prefix.num_measurements+1)
    bad = copy.deepcopy(body)
    next(op for op in bad['ops'] if op['n_records'])['record_base'] += 1
    with pytest.raises(ValueError, match='captured body'):
        actual_records.global_record_map(pn, bad, post, program, prefix_records=prefix.num_measurements)
    result.update(program_digest=program['program_digest'], input_stabilizers=rows,
                  scope='actual P-N records and input stabilizer signs in global production record coordinates',
                  production_acceptance=False, full_input_output_frame_bridge_verified=False)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_global_record_map.json').write_text(json.dumps(result, indent=2)+'\n')
