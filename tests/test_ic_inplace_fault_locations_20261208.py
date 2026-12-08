"""Explain physical locations of undetected faults in the candidate circuit."""
import stim
import gen
from test_ic_inplace_direct_escape_20261208 import OUT,write


def test_explain_d3_edge_undetected_faults():
    folder=OUT/'encoded_site/physical/d3_D15_j0075'
    circuit=stim.Circuit((folder/'circuit.stim').read_text())
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    explanations=noisy.explain_detector_error_model_errors(
        dem_filter=stim.DetectorErrorModel('error(1) L0'),reduce_to_one_representative_error=False)
    write(folder/'undetected_locations_v3.json',dict(explanations=[str(e) for e in explanations]))
