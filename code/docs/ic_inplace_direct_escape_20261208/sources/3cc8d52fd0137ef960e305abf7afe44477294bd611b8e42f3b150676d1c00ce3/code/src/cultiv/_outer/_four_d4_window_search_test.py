"""Witness search only: no lower-bound claim follows from search exhaustion."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._construction import _pheno_window as pwin


def test_actual_d4_observable_three_witness_search(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    raw = (origin / 'd4_window_ideal.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    original = stim.Circuit(raw.decode())
    circuit = stim.Circuit()
    for op in original.flattened():
        if op.name != 'OBSERVABLE_INCLUDE' or int(op.gate_args_copy()[0]) == 3:
            circuit.append(op)
    mapping = json.loads((origin / 'd4_window_mapping.json').read_text())
    def key(q):
        return tuple(map(key, q)) if isinstance(q, list) else q
    keys = [key(q) for q in mapping['keys'][:original.num_qubits]]
    space = SimpleNamespace(qubits=keys, idx={q: i for i, q in enumerate(keys)})
    built = {'circuit': circuit, 'space': space}
    result = pwin._search_upper(built, pwin._dem(circuit, decompose=False), 3)
    result.update(physical_acceptance=False, scope='heuristic witness search for observable 3; no lower bound',
                  original_window_sha256=hashlib.sha256(raw).hexdigest())
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_observable_three_witness_search.json').write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_joint_tool_mismatch_count', 'd4_g3B_observable_three_witness_search',
                    ['returned witness does not re-inject'] if result.get('status') == 'found' and not result.get('verified') else [], result)
