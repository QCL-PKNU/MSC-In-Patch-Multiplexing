"""Capture every physical body record, including earlier frame controls."""

import hashlib
import json
import os
from pathlib import Path

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs, _four_d4_post as post


def install_body_capture(tmp_path, monkeypatch):
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    saved = {}
    original_memory = fs.neighbour_memory
    def memory(code, q2i, slot, corner, **kwargs):
        result = original_memory(code, q2i, slot, corner, **kwargs)
        if slot == 4:
            saved['q2i'] = q2i
        return result
    monkeypatch.setattr(fs, 'neighbour_memory', memory)
    original_circuit = post.PostProduction.circuit
    def capture(prod, **kwargs):
        circuit = original_circuit(prod, **kwargs)
        selected = prod.post_side
        spectators = {s: v for s, v in prod.side_qubits.items() if s != selected}
        all_spectators = set().union(*spectators.values())
        segments = [sg for sg in prod.segments if sg['label'] in ('strip_prep', 'merge_round', 'strip_measure', 'post_round')]
        lo, hi = segments[0]['layers'][0], segments[-1]['layers'][1]
        record, body = segments[0]['records'][0], []
        for t in range(lo, hi):
            for op in prod.stream.blocks[t]:
                count = sfc._n_meas(op.name, op.targets)
                if op.tag in ('ann', 'ann_fixed') or op.name in sfc._NOISE:
                    assert count == 0
                    continue
                touched = set(op.targets)
                if touched & all_spectators:
                    assert any(touched <= v for v in spectators.values())
                else:
                    assert all(type(q) is int for q in op.targets)
                    body.append({'name': op.name, 'targets': op.targets, 'args': op.args,
                                 'layer': t, 'record_base': record, 'n_records': count})
                record += count
        assert record == segments[-1]['records'][1]
        artifact = {'scope': 'actual complete strip/merge/post physical body', 'production_acceptance': False,
                    'q2i': [[q, i] for q, i in saved['q2i'].items()], 'segments': segments, 'ops': body,
                    'program_sha256': hashlib.sha256(str(circuit).encode()).hexdigest(),
                    'post_source_sha256': post.SOURCE_SHA256}
        (folder/'d4_actual_body_records.json').write_text(json.dumps(artifact, indent=2, default=str)+'\n')
        return circuit
    monkeypatch.setattr(post.PostProduction, 'circuit', capture)
    return folder


def test_actual_body_record_capture(tmp_path, monkeypatch):
    from cultiv._outer._four_d4_production_test import run_computational_adapters
    folder = install_body_capture(tmp_path, monkeypatch)
    monkeypatch.setattr(fs, 'actual_instance', post.actual_instance)
    result = run_computational_adapters(tmp_path, monkeypatch, factorized=True, verified_prefix=True)
    assert result['program_flow']['ok']
    (folder/'d4_body_audited_program.json').write_text(json.dumps(result, indent=2)+'\n')
