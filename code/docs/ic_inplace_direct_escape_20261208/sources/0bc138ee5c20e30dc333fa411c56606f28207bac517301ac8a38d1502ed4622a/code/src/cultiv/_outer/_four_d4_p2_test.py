"""Unchanged phenomenological P2 distance judge on the actual D4 window."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import stim

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._construction import _pheno_window as pwin


def test_d4_g3b_window_distances(tmp_path):
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    raw = (origin / 'd4_window_ideal.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    circuit = stim.Circuit(raw.decode())
    meta = json.loads((origin / 'd4_window_metadata.json').read_text())
    mapping = json.loads((origin / 'd4_window_mapping.json').read_text())
    def key(q):
        return tuple(map(key, q)) if isinstance(q, list) else q
    keys = [key(q) for q in mapping['keys'][:circuit.num_qubits]]
    built = {'circuit': circuit, 'space': SimpleNamespace(qubits=keys, idx={q: i for i, q in enumerate(keys)}),
             'observables': {int(j): v for j, v in meta['observables'].items()},
             'endpoint': 'syndrome', 'endpoint_assumption': pwin.ENDPOINT_ASSUMPTION}
    report = pwin.window_distances(built, required=15, verify=True, search=False)
    report.update(window_sha256=hashlib.sha256(raw).hexdigest(), physical_acceptance=False,
                  scope='phenomenological P2 window only; not gate-level distance or actual production acceptance')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_window_distances.json').write_text(json.dumps(report, indent=2)+'\n')
    problems = [] if report.get('all_pass') else ['P2 window distances not all certified >=15']
    _metrics.record('four_d4_p2_distance_mismatch_count', 'd4_g3B_window_distances', problems, report)


def test_d4_g3b_exact_projected_window_distances(tmp_path):
    from cultiv._outer import _four_d4_p2 as d4p2
    origin = REPO_ROOT / '.collab/checks/20261118-105005-136691/pytest-outer-diagnostic'
    raw = (origin / 'd4_window_ideal.stim').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    circuit = stim.Circuit(raw.decode())
    meta = json.loads((origin / 'd4_window_metadata.json').read_text())
    mapping = json.loads((origin / 'd4_window_mapping.json').read_text())
    def key(q):
        return tuple(map(key, q)) if isinstance(q, list) else q
    keys = [key(q) for q in mapping['keys'][:circuit.num_qubits]]
    built = dict(meta, circuit=circuit, space=SimpleNamespace(qubits=keys, idx={q: i for i, q in enumerate(keys)}),
                 observables={int(j): v for j, v in meta['observables'].items()},
                 endpoint='syndrome', endpoint_assumption=pwin.ENDPOINT_ASSUMPTION)
    report = d4p2.window_distances(built)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_g3B_exact_projected_window_distances.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_p2_distance_mismatch_count', 'd4_g3B_exact_projected_window_distances',
                    [] if report['all_pass'] else ['P2 distances not all certified >=15'], report)
