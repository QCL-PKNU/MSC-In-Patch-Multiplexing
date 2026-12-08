"""Independently audit the rank of deterministic measurement constraints."""
import stim
import gen
from test_ic_inplace_direct_escape_20261208 import OUT,write
from cultiv._construction._anchored_graft import _add,_reduce


def test_detector_completeness():
    folder=OUT/'encoded_site/physical/d3_D15_j0075'
    c=stim.Circuit((folder/'circuit.stim').read_text()).flattened()
    p={};obs=0;nm=0
    for inst in c:
        if inst.name in ('DETECTOR','OBSERVABLE_INCLUDE'):
            row=0
            for t in inst.targets_copy():row^=1<<(nm+t.value)
            if inst.name=='DETECTOR':_add(row,p)
            else:obs^=row
        else:
            one=stim.Circuit();one.append(inst);nm+=one.num_measurements
    write(folder/'detector_completeness_v3.json',dict(determined=c.count_determined_measurements(),
        detector_rank=len(p),detectors=c.num_detectors,measurements=nm,
        observable_independent=bool(_reduce(obs,p))))
