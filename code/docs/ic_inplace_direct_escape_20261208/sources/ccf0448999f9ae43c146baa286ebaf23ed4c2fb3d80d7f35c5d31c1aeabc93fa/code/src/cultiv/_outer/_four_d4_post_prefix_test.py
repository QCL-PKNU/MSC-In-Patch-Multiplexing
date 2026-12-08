"""Byte-level regression up to the exact approved physical change boundary."""

import hashlib
import json
import os
from pathlib import Path

import stim

from cultiv._outer import REPO_ROOT, _four_d4_prefix as prefix


def test_actual_pn_unchanged_before_post_and_input_prefix_pinned(tmp_path):
    old = REPO_ROOT/'.collab/checks/20261118-130640-837509/pytest-outer-diagnostic'
    new = REPO_ROOT/'.collab/checks/20261118-135555-451060/pytest-outer-diagnostic'
    a = stim.Circuit((old/'actual_snapshot_0.stim').read_text())
    b = stim.Circuit((new/'actual_snapshot_0.stim').read_text())
    report = json.loads((old/'d4_d3c0W_actual_production_program_factorized_cached_prefix.json').read_text())
    boundary = report['marks']['B_merge_end']
    before_a, before_b = prefix.cut_layers(a, boundary), prefix.cut_layers(b, boundary)
    assert before_a == before_b
    assert a.num_qubits == b.num_qubits
    assert b.num_ticks-a.num_ticks == 12
    assert b.num_measurements-a.num_measurements == 227
    assert (old/'actual_prefix.stim').read_bytes() == (new/'actual_prefix.stim').read_bytes()
    assert (old/'actual_prefix_relations.json').read_bytes() == (new/'actual_prefix_relations.json').read_bytes()
    result = {'unchanged_before_layer': boundary, 'pn_qubits': b.num_qubits,
              'extra_layers': 12, 'extra_pn_records': 227,
              'pn_before_post_sha256': hashlib.sha256(str(before_b).encode()).hexdigest(),
              'input_prefix_sha256': hashlib.sha256((new/'actual_prefix.stim').read_bytes()).hexdigest(),
              'production_acceptance': False}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_post_unchanged_prefix.json').write_text(json.dumps(result, indent=2)+'\n')
