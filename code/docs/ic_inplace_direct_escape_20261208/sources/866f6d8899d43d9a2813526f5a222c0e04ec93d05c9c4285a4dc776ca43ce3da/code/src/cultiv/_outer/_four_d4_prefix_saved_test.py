"""Replay the actual assembled input contract with the frozen backward oracle."""

import hashlib
import json
import os
from pathlib import Path
import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_seam as fs


def test_actual_saved_prefix_all_relations(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-124335-342246/pytest-outer-diagnostic'
    pins = {'actual_prefix.stim': 'e97b80229d950550f03f5b978aed58d3c361bc7f0c14336b102cb6e5b21e57a8',
            'actual_prefix_relations.json': '2ac218b0b1fa4ea810dcc6544603e9b80e73cef64377494ba07d4273d42db7c7'}
    raw = {name: (origin / name).read_bytes() for name in pins}
    assert {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()} == pins
    circuit = stim.Circuit(raw['actual_prefix.stim'].decode())
    relations = [dict(r, records=int(r['records'], 16)) for r in json.loads(raw['actual_prefix_relations.json'])]
    assert len(relations) == 225 and circuit.num_measurements == 27632 and circuit.num_qubits == 2281
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    report = {'scope': 'actual production prefix, all declared signed relations; full snapshot checked separately',
              'inputs': pins, 'physical_acceptance': False, 'n_relations': len(relations),
              'checked': 0, 'failed': [], 'batches': []}
    for start in range(0, len(relations), 25):
        batch = relations[start:start+25]
        result = fs.verify_prefix_relations(circuit, batch)
        report['checked'] += len(batch)
        report['failed'] += result['failed']
        report['batches'].append(result)
        (folder / 'actual_prefix_backward_relations.json').write_text(json.dumps(report, indent=2)+'\n')
    problems = [] if all(r['ok'] for r in report['batches']) else ['actual prefix signed relation failed']
    _metrics.record('four_d4_actual_prefix_relation_mismatch_count', 'actual_prefix_backward_relations', problems, report)
