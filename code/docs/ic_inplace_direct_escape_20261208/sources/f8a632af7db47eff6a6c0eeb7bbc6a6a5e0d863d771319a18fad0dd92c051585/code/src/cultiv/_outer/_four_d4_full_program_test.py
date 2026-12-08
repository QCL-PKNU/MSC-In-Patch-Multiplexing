"""Extract complete, hash-bound programs for full-schedule packing checks."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv._outer import REPO_ROOT, _four_seam as fs
from cultiv._outer import _four_d4_candidate as candidate, _four_d4_realisation as realisation
from cultiv._outer import _four_d4_memory as memory, _four_d4_post as post
from cultiv._outer._four_d4_post_audit_test import circuit_layers
from cultiv._outer import _cost

CASES = [
    (0, 'W', 'B', '20261118-140628-438358', 'd4_body_audited_program.json',
     'eba1c8cfcd012e69e7c21a00a0e57c2afb123560072b05fa0904008ae01d63b9'),
    (1, 'N', 'A', '20261118-182702-448379', 'd4_d3c1N_actual_post2.json',
     '13d269e70c1d7e18923ced8a147f8169d2c2dfab1b2c9703c5cb221ec01fb887'),
    (2, 'N', 'B', '20261118-204204-757439', 'd4_d3c2N_actual_post2.json',
     '6547082a95d413eb88157897ba880e44ee89db687da77c5c2280a2ee99f4e597'),
    (3, 'S', 'A', '20261118-204206-416004', 'd4_d3c3S_actual_post2.json',
     '3c437c881459b94b38ae90209d57b2bc27d4515e656c77acf78c9c6c300cb662'),
]


class AssemblyCaptured(Exception):
    pass


@pytest.mark.parametrize('c,side,colour,check,program_name,pin', CASES, ids=['c0', 'c1', 'c2', 'c3'])
def test_extract_verified_full_program(tmp_path, monkeypatch, c, side, colour, check, program_name, pin):
    original = json.loads((REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic'/program_name).read_text())
    assert original['program_digest'] == pin and original['program_flow']['ok']
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent/f'd3c{c}{side}'
    folder.mkdir()
    built = candidate.rebuild(REPO_ROOT/f'code/docs/outer/d4_d3c{c}{side}_g3o0k{colour}_distance_candidate_20261118.json',
        d=3, c=c, side=side, cand=f'g3o0k{colour}')
    realised = realisation.realise(built, full_instrument=False)
    assert realised['hardware']['ok']
    monkeypatch.setattr(fs, 'neighbour_memory', memory.factory(fs.neighbour_memory,
        cache_rounds=True, unbounded_symbols=True))
    assemble = post.PostProduction.circuit
    def capture(prod, **kwargs):
        # Keep the frozen noisy IC/Escape policy as well as its already
        # verified noiseless projection. No new suffix noise is introduced.
        noisy = assemble(prod, noiseless=False)
        circuit = noisy.without_noise()
        text = str(circuit)
        assert hashlib.sha256(text.encode()).hexdigest() == pin
        geometry_path = REPO_ROOT/f'.collab/checks/{check}/pytest-outer-diagnostic/d4_actual_body_records.json'
        geometry = json.loads(geometry_path.read_text())
        assert geometry['program_sha256'] == pin
        positions = {i: tuple(q) for q, i in geometry['q2i']}
        assert all(positions[i] == tuple(q) for q, i in prod.q2i.items())
        assert set(positions) == set(range(circuit.num_qubits))
        assert len(set(positions.values())) == len(positions)
        profile = _cost.independent_activation(circuit_layers(circuit))
        seen, expected = set(), []
        for block in prod.stream.blocks:
            for op in block:
                if op.name in ('R', 'RX'):
                    seen.update(op.targets)
            expected.append(len(seen))
        assert profile == expected
        (folder/'program.stim').write_text(text)
        noisy_text = str(noisy)
        (folder/'program_noisy.stim').write_text(noisy_text)
        report = {'program_digest': pin, 'prior_complete_program_check': check,
            'noisy_program_digest': hashlib.sha256(noisy_text.encode()).hexdigest(),
            'geometry_audit_sha256': hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
            'noise_scope': 'unchanged frozen internal IC/Escape channels; native suffix as assembled; no adopted full noise-policy claim',
            'case': [3, c, side, f'g3o0k{colour}'], 'positions': positions,
            'n_qubits': circuit.num_qubits, 'n_records': circuit.num_measurements,
            'n_detectors': circuit.num_detectors, 'n_observables': circuit.num_observables,
            'activation': {'K': sum(profile), 'profile': profile, 'independent_equal': True},
            'segments': prod.segments, 'layout': original['ctx_layout'],
            'post_source_sha256': post.SOURCE_SHA256,
            'scope': 'entire actual individual program, including internal preparation and all spectators; exact pinned physical circuit; no new logical proof claimed',
            'production_acceptance': False, 'common_layout_accepted': False}
        (folder/'program.json').write_text(json.dumps(report, indent=2)+'\n')
        # End at extraction, before rerunning the already completed proof.
        # Nothing returns a fabricated prefix/flow certification to assembly.
        raise AssemblyCaptured()
    monkeypatch.setattr(post.PostProduction, 'circuit', capture)
    dom = built['dom']
    with pytest.raises(AssemblyCaptured):
        post.actual_instance(3, c, side, m_work=built['code'], rc=realised['rc'], ba=dom['ba'],
            relabel=dom['relabel'], strip=built['strip'], n_code=dom['n'],
            ctx_layout=original['ctx_layout'], local_symbols=True, flow=False, window=False)
