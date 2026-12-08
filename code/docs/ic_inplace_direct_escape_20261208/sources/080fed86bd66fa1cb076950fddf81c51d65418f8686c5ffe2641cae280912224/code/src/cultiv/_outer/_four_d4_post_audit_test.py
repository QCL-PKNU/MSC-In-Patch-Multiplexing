"""Independent physical post projection and cumulative activation accounting."""

import hashlib
import json
import os
from pathlib import Path

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _cost, _four_seam as fs, _four_d4_post as post


def circuit_layers(circuit):
    layer = []
    for inst in circuit.flattened():
        if inst.name == 'TICK':
            yield layer
            layer = []
        else:
            layer.append(inst)
    yield layer


def install_post_audit(tmp_path, monkeypatch):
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
        seen, profile = set(), []
        for block in prod.stream.blocks:
            for op in block:
                if op.name in ('R', 'RX'):
                    seen.update(op.targets)
            profile.append(len(seen))
        independent = _cost.independent_activation(circuit_layers(circuit))
        assert profile == independent
        stages = [s for s in prod.segments if s['label'] == 'post_round']
        assert len(stages) == 2
        lo, hi = stages[0]['layers'][0], stages[-1]['layers'][1]
        active_at_start = set()
        for block in prod.stream.blocks[:lo]:
            for op in block:
                if op.name in ('R', 'RX'):
                    active_at_start.update(op.targets)
        # Check the library's cumulative-activation rule on the entire post
        # interval, seeded with the already active set; idle qubits still count.
        import stim
        seed = [stim.CircuitInstruction('R', sorted(active_at_start))]
        short = sfc.Stream()
        short.blocks = prod.stream.blocks[lo:hi]
        post_circuit = sfc.stream_to_circuit(short, keep_annotations=False).without_noise()
        lib = _cost.activation_counts([seed] + list(circuit_layers(post_circuit)))[1:]
        assert lib == profile[lo:hi]
        assert all(v == profile[lo] for v in profile[lo:])
        artifact = {'scope': 'actual physical post projection; full window correspondence remains separate',
                    'production_acceptance': False, 'q2i': [[q, i] for q, i in saved['q2i'].items()],
                    'side_qubits': {s: sorted(v) for s, v in prod.side_qubits.items()},
                    'selected': prod.post_side, 'stages': stages,
                    'active': prod.active[lo:hi], 'idle_intervals': prod.post_idle_intervals,
                    'blocks': [[{'name': o.name, 'targets': o.targets, 'args': o.args, 'tag': o.tag}
                                for o in block if o.name not in sfc._NOISE and o.tag not in ('ann', 'ann_fixed')]
                               for block in prod.stream.blocks[lo:hi]],
                    'cost': {'label': _cost.UNCERTIFIED, 'K': sum(profile), 'n_layers': len(profile),
                             'post_K': sum(profile[lo:hi]), 'active_post': profile[lo],
                             'additional_12_layers_K': 12*profile[lo] if hi-lo == 24 else None,
                             'post_layers': hi-lo,
                             'excess_over_24_layer_reference_K': (hi-lo-24)*profile[lo],
                             'full_independent_scan_equal': True, 'post_library_equal': True},
                    'program_sha256': hashlib.sha256(str(circuit).encode()).hexdigest(),
                    'post_source_sha256': post.SOURCE_SHA256}
        (folder/'d4_post_physical_projection.json').write_text(json.dumps(artifact, indent=2, default=str)+'\n')
        saved['artifact'] = artifact
        return circuit
    monkeypatch.setattr(post.PostProduction, 'circuit', capture)
    return folder, saved


def test_actual_post_physical_audit(tmp_path, monkeypatch):
    from cultiv._outer._four_d4_production_test import run_computational_adapters
    folder, saved = install_post_audit(tmp_path, monkeypatch)
    monkeypatch.setattr(fs, 'actual_instance', post.actual_instance)
    result = run_computational_adapters(tmp_path, monkeypatch, factorized=False, verified_prefix=True)
    assert result['program_flow']['ok'] and not result['boundary_state_problems']
    assert saved['artifact']['program_sha256'] == result['program_digest']
    assert result['production_window_correspondence']['ledger']['p_post_rounds'] == 2
    (folder/'d4_post_audited_program.json').write_text(json.dumps(result, indent=2)+'\n')
