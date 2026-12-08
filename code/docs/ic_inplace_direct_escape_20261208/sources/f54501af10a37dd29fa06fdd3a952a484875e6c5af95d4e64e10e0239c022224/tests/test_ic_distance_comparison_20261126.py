"""New experiment adapters. Run only through the existing collab checks."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from cultiv import ic_distance_comparison as cmp
from cultiv import ic_capacity

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'code/docs/ic_distance_comparison_20261126'


def save(name, value):
    OUT.mkdir(exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    (OUT/(name+'.json')).write_text(text)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/(name+'.json')).write_text(text)


def test_contract_and_prefix():
    save('d3_prefix_comparison', dict(generated=str(cmp.prefix(3)), prior=str(ic_capacity.ic_prefix())))
    # Stored Stim text rounds detector-center coordinates. Require exact
    # serialized equality AND exact gates, records and semantic coordinates.
    generated, prior = cmp.prefix(3), ic_capacity.ic_prefix()
    assert str(generated) == str(prior)
    assert len(generated) == len(prior)
    for a, b in zip(generated, prior):
        assert a.name == b.name and a.targets_copy() == b.targets_copy()
        if a.name == 'DETECTOR':
            assert a.gate_args_copy()[2:] == b.gate_args_copy()[2:]
        else:
            assert a.gate_args_copy() == b.gate_args_copy()
    for D in (15, 19, 23):
        assert cmp.placements(3, D) == tuple(ic_capacity.enumerate_placements(ic_capacity.existing_allocation(D)))
    for d in (3, 5):
        base = cmp.prefix(d)
        assert base.num_measurements == {3: 14, 5: 93}[d]
        save(f'prefix_d{d}', dict(d1=d, qubits=base.num_qubits, ticks=base.num_ticks,
             measurements=base.num_measurements, detectors=base.num_detectors,
             sha256=cmp.digest(base)))
    save('preregistration', dict(dcolors=[3,5], D=[15,19,23], p=.0001,
        IC_shots_per_layout=100000, seed_base=202611260100,
        existing_allocation_qubits=[489,761,1097], new_hardware_qubits=0,
        IC_circuit='unchanged existing unitary cultivation, connected prefix, all actual IC detectors',
        statistical_interval='individual Wilson 95%; not simultaneous',
        final_acceptance_definition='one attempt, uniform actual passing winner, no retry, Escape postselection and gap>=20',
        final_probability_requires='a validated in-allocation Escape for every selectable site',
        new_Escape_construction=False, simulation='Clifford/Y proxy'))


@pytest.mark.parametrize('D', (15,19,23))
def test_d5_search(D):
    row = cmp.search(5, D, seconds=120)
    save(f'd5_D{D}_packing', row)
    assert row['lower_bound'] > 0
    assert row['lower_bound'] <= row['upper_bound']
    save(f'd5_D{D}_escape_allocation', cmp.reference_escape_allocation(5,D,row))


@pytest.mark.parametrize('d,D', [(d,D) for d in (3,5) for D in (15,19,23)])
def test_execute(d,D):
    if d==3:
        old=ROOT/f'code/docs/ic_capacity_20261126/D{D}_packing.json'
        row=json.loads(old.read_text())
        row['d1']=3
        save(f'd3_D{D}_packing',row)
    else:
        row=json.loads((OUT/f'd5_D{D}_packing.json').read_text())
    result,ideal,noisy=cmp.audit_and_sample(row,shots=100000,
        noise_strength=.0001,seed=202611260100+d*100+D)
    save(f'd{d}_D{D}_execution',result)
    (OUT/f'd{d}_D{D}_ideal.stim').write_text(str(ideal))
    (OUT/f'd{d}_D{D}_noisy.stim').write_text(str(noisy))
    save(f'd{d}_D{D}_escape_allocation',cmp.reference_escape_allocation(d,D,row))

