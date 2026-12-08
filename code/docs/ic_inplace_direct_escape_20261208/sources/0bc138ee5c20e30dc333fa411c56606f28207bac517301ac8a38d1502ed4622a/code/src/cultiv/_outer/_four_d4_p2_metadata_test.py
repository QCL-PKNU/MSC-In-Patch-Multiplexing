"""An omitted observable must never turn a partial P2 report into acceptance."""

import pytest
import stim

from cultiv._outer import _four_d4_p2 as p2


@pytest.mark.parametrize('observables', [{0: 1}, {1: 2}, {0: 1, 1: 2, 2: 3}, {'0': 1, '1': 2}, {False: 1, True: 2}])
def test_missing_extra_or_noninteger_observables_rejected(observables):
    circuit = stim.Circuit('R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-1]')
    with pytest.raises(ValueError, match='observable metadata coverage'):
        p2.window_distances({'circuit': circuit, 'observables': observables})


def test_dem_cannot_silently_drop_an_observable(monkeypatch):
    circuit = stim.Circuit('R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]')
    monkeypatch.setattr(p2.pwin, '_dem', lambda *args, **kwargs: stim.DetectorErrorModel())
    with pytest.raises(ValueError, match='DEM observable coverage'):
        p2.window_distances({'circuit': circuit, 'observables': {0: 1}})
