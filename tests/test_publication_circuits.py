"""Integrity and structural smoke checks for the adopted publication inputs."""
import csv
import hashlib
import json
from pathlib import Path

import pytest
import stim

from msc_multiplexing.circuits import (
    DISTANCES, RATES, SITE_COUNTS, _bundle, branch_circuit, data_directory,
    detector_layers, load_case, measurement_layers,
)


@pytest.mark.parametrize('d', [3, 5])
def test_complete_frozen_grid(d):
    total = 0
    for D, expected in zip(DISTANCES, SITE_COUNTS[d]):
        raw = _bundle(str(data_directory()), d, D)
        mux = raw['multiplexing']
        assert len(mux['tails']) == expected == raw['layout']['N']
        assert raw['layout']['verified']
        total += expected
        for p in RATES:
            key = str(round(p * 10000))
            for source in [mux, raw['gidney']]:
                for metadata in source['decoder_metadata'][key].values():
                    policy = metadata['policy']
                    assert set(policy['fixed']).isdisjoint(policy['soft'])
                    assert set(policy['fixed']) | set(policy['soft']) == set(policy['post'])
                    assert set(map(int, metadata['frequency'])) == set(policy['soft'])
                    assert bool(metadata['conditioned']) == bool(policy['soft'])
                    assert bool(metadata['expected_residual_sha256']) == bool(policy['soft'])
        case = load_case(d, D, .001)
        assert case['N'] == expected
        assert len(case['groups']) == expected
        assert len(case['timing']) == case['prefix'].num_detectors
        assert sorted(x for group in case['groups'] for x in group) == list(range(case['prefix'].num_detectors))
        assert len(measurement_layers(case['prefix'])) == case['I']
        for j, tail in enumerate(case['tails']):
            profile = tail['profile']
            assert profile['I'] == case['I']
            assert len(profile['q']) == profile['L']
            assert len(profile['t']) == profile['L']
            assert len(profile['dl']) == tail['circuit'].num_detectors
            assert min(profile['dl']) >= case['I'] + 1
            assert max(profile['dl']) <= profile['L']
            assert len(measurement_layers(tail['circuit'])) == profile['L'] - case['I']
            assert len(case['groups'][j]) == (14 if d == 3 else 89)
            if d == 3:
                assert all(raw['multiplexing']['tails'][j]['proof'][k] for k in ['projection','ideal256','winner_data_preserved'])
        control = load_case(d, D, .001, 'Gidney')
        assert control['N'] == 1
        profile = control['tails'][0]['profile']
        assert len(measurement_layers(control['full_circuit'])) == profile['L']
        assert detector_layers(control['full_circuit']) == control['timing'] + profile['dl']
        assert control['prefix'].num_detectors == len(control['groups'][0])
        assert control['tails'][0]['circuit'].num_detectors == len(profile['dl'])
    assert total == (176 if d == 3 else 77)


@pytest.mark.parametrize('d,r', [(3, 0), (3, 8), (5, 0), (5, 4)])
def test_noise_scaling_and_ideal_branch(d, r):
    reference = load_case(d, 15, .001)
    alternate = load_case(d, 15, .004)
    before, after = reference['references'][r], alternate['references'][r]
    assert before.without_noise() == after.without_noise()
    assert str(after) != str(before)
    assert hashlib.sha256(str(after).encode()).hexdigest() == alternate['decoder_metadata'][r]['expected_noisy_sha256']
    # Deterministic ideal detectors are checked on the actual physical branch;
    # this is a functional smoke check, not a repeat of the Monte Carlo study.
    full = branch_circuit(reference, r)
    assert full.num_observables == 1
    full.without_noise().detector_error_model(allow_gauge_detectors=False)


def test_reject_unsupported_protocols():
    with pytest.raises(ValueError):
        load_case(3, 17, .001)
    with pytest.raises(ValueError):
        load_case(3, 15, .0007)
    with pytest.raises(ValueError):
        load_case(3, 15, .001, 'Figure7')


def test_compact_archived_evidence():
    folder = data_directory() / 'evidence'
    records = json.loads((folder / 'manifest.json').read_text())
    for name, record in records.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == record['sha256']
    with (folder / 'd3_branches.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 176
    with (folder / 'd5_branches.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 77
    assert all(row[key] == 'True' for row in rows
               for key in ('pass_256', 'ic_preserved', 'no_reset', 'signed_XYZ'))
    assert json.loads((folder / 'd5_summary.json').read_text())['passed']
