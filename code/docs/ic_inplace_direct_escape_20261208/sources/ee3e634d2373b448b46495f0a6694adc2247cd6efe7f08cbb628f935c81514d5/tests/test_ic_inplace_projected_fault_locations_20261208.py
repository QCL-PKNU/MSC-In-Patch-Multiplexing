"""Locate rejected undetected physical faults without changing acceptance."""
import re
from collections import Counter
import stim
import gen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_explain_undetected_projected_faults():
    folder=OUT/'projected_graft/physical_dual/d3_D15_j0075';c=stim.Circuit((folder/'circuit.stim').read_text())
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(c)
    es=noisy.explain_detector_error_model_errors(dem_filter=stim.DetectorErrorModel('error(1) L0'),reduce_to_one_representative_error=False)
    blocks='\n'.join(map(str,es)).split('CircuitErrorLocation {')[1:]
    locations=[]
    for text in blocks:
        tick=re.search(r'after (\d+) TICKs',text);pauli=re.search(r'flipped_pauli_product: ([^\n]+)',text)
        locations.append(dict(tick=int(tick.group(1)) if tick else None,pauli=pauli.group(1) if pauli else None,detail=text[:1100]))
    write(folder/'undetected_locations_resource_v4.json',dict(count=len(locations),locations=locations))
