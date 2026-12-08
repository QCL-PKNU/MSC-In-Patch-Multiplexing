import random
import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_factor as factor


def test_partition_preserves_all_signed_generators_and_records():
    rng = random.Random(7231)
    fixtures = [stim.Circuit(s) for s in ['', 'QUBIT_COORDS 7', 'MPAD 1 0 1',
        'R 0 1 2 3\nMPP !X0*Y1 Z2*X3\nMRX !0\nMRY 1\nM 2\nMPAD 0 1\nDEPOLARIZE1(0.1) 7',
        'RX 0 2\nCX 0 1 2 3\nMXX 0 1 2 3\nMZZ 0 1 2 3\nRY 1 3\nMY 1 3']]
    for _ in range(40):
        circuit = stim.Circuit()
        for _ in range(30):
            group = rng.choice([(0, 1), (3, 6)])
            name = rng.choice(['R', 'RY', 'RX', 'MR', 'MRX', 'MRY', 'M', 'MX', 'MY', 'H', 'S', 'Y', 'CX', 'CZ', 'MXX', 'MYY'])
            targets = list(group) if name in ('CX', 'CZ', 'MXX', 'MYY') else [rng.choice(group)]
            circuit.append(name, targets)
        fixtures.append(circuit)
    for circuit in fixtures:
        old, new = fs.flows_symbolic(circuit), factor.flows_symbolic(circuit)
        assert sorted(old.pop('flows')) == sorted(new.pop('flows'))
        assert old == new
        old, new = fs.flow_space(circuit), factor.flow_space(circuit)
        assert sorted(old.pop('flows')) == sorted(new.pop('flows'))
        assert old == new


def test_actual_saved_prefix_partitioned_full_snapshot(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path
    from cultiv._outer import REPO_ROOT, _metrics
    from cultiv._outer import _four_d4_flow as fast
    origin = REPO_ROOT / '.collab/checks/20261118-124335-342246/pytest-outer-diagnostic'
    pins = {'actual_prefix.stim': 'e97b80229d950550f03f5b978aed58d3c361bc7f0c14336b102cb6e5b21e57a8',
            'actual_prefix_relations.json': '2ac218b0b1fa4ea810dcc6544603e9b80e73cef64377494ba07d4273d42db7c7'}
    raw = {name: (origin / name).read_bytes() for name in pins}
    assert {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()} == pins
    circuit = stim.Circuit(raw['actual_prefix.stim'].decode())
    parts, _ = factor.factor(circuit)
    snapshot = factor.flow_space(circuit)
    report = {k: v for k, v in snapshot.items() if k not in ('flows', 'stim_flows')}
    report.update(inputs=pins, component_sizes=[len(p['qubits']) for p in parts],
                  source_sha256=factor.SOURCE_SHA256, physical_acceptance=False,
                  scope='actual production prefix complete global two-path flow space and relation membership')
    problems = []
    if snapshot['status'] == 'complete':
        span = fast.SparseSpan(snapshot['flows'], circuit.num_qubits)
        failed = []
        relations = json.loads(raw['actual_prefix_relations.json'])
        for row in relations:
            x = sum(1 << q for q, b in row['pauli'] if b in 'XY')
            z = sum(1 << q for q, b in row['pauli'] if b in 'ZY')
            if span.member((0, 0, x, z, int(row['records'], 16), row['b'])) != 'signed':
                failed.append(row['name'])
        report['relation_membership'] = {'checked': len(relations), 'failed': failed}
        if failed: problems.append('actual prefix relation not in complete signed snapshot')
    else:
        problems.append('actual prefix complete snapshot not certified')
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'actual_prefix_factorized_snapshot.json').write_text(json.dumps(report, indent=2)+'\n')
    _metrics.record('four_d4_actual_prefix_snapshot_mismatch_count', 'actual_prefix_factorized_snapshot', problems, report)
