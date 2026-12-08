import pytest
import stim
from cultiv._outer._four_d4_retry_binding import verify_source_prefix


def test_source_binding_accepts_only_detector_text_roundtrip():
    prefix = stim.Circuit('R 0\nX_ERROR(0.001) 0\nTICK\nM 0')
    prefix.append('DETECTOR',[stim.target_rec(-1)],[1/7,0,0])
    source = stim.Circuit(str(prefix)+'\nTICK\nR 1')
    assert verify_source_prefix(source,prefix,boundary=2)['detector_text_roundtrips'] == 1
    for fault in ('gate','record','noise','coordinate','missing','boundary'):
        altered = prefix.copy()
        boundary = 2
        if fault == 'gate': altered = stim.Circuit(str(prefix).replace('R 0','RX 0'))
        elif fault == 'record': altered = stim.Circuit(str(prefix).replace('rec[-1]','rec[-2]'))
        elif fault == 'noise': altered = stim.Circuit(str(prefix).replace('0.001','0.002'))
        elif fault == 'coordinate': altered = stim.Circuit(str(prefix).replace('0.142857','0.2'))
        elif fault == 'missing': altered = prefix[:-1]
        else: boundary = 3
        with pytest.raises(ValueError): verify_source_prefix(source,altered,boundary=boundary)
