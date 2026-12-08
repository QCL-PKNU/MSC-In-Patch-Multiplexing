import pytest
import stim

from cultiv._outer import _four_seam as fs
from cultiv._outer import _four_d4_prefix as fast


def test_prefix_cut_is_byte_equal_to_full_layer_extraction():
    fixtures = ['', 'TICK\nTICK', 'R 0\nM 0', 'R 0\nTICK\nM 0\nTICK\nTICK\nX 0',
                'REPEAT 4 {\nR 0\nTICK\nM 0\nDETECTOR(1,2) rec[-1]\nSHIFT_COORDS(0,1)\nTICK\n}\nH 1',
                'RX 0 1\nMPP X0*X1\nTICK\nMPP Z0*Z1\nOBSERVABLE_INCLUDE(0) rec[-1]']
    for text in fixtures:
        circuit = stim.Circuit(text)
        for count in range(len(fs.layers(circuit))+3):
            assert fast.cut_layers(circuit, count) == fs.join(fs.layers(circuit)[:count])
    with pytest.raises(ValueError):
        fast.cut_layers(stim.Circuit(), -1)


def test_prefix_judges_and_negative_controls_unchanged(monkeypatch):
    circuit = stim.Circuit('R 0\nRX 1\nTICK\nM 0 1\nTICK\nX 0\nTICK')
    monkeypatch.setattr(fs, 'connected_to_master', lambda *args: {})
    for record, sign, expected in [(0, 0, True), (0, 1, False), (1, 0, False)]:
        rels = [{'name': 'Z0', 'pauli': [(0, 'Z')], 'records': 1 << record, 'b': sign}]
        monkeypatch.setattr(fs, 'prefix_relations', lambda *args: rels)
        for snapshot in (False, True):
            old = fs.prefix_contract(3, 0, circuit, [], {}, b_prep=2, snapshot=snapshot)
            new = fast.prefix_contract(3, 0, circuit, [], {}, b_prep=2, snapshot=snapshot)
            assert old == new and new['ok'] == expected
