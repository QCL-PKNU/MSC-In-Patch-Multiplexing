"""Locate physical single faults behind an undetected logical DEM mechanism."""
import json
import os
from pathlib import Path
import pytest
import gen
import stim
from cultiv.anchored_escape import make_anchored_escape_example
from cultiv._construction._anchored_graft import distance_witness
from cultiv._construction._anchored_matchable import assign_seam_colors,ablate_to_degree_two
from test_anchored_colored_execution import load_candidate

@pytest.mark.parametrize('kind',['edge','interior'])
def test_fault_location(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    c,init=load_candidate(kind);colors,_=assign_seam_colors(c);final=ablate_to_degree_two(c,colors)
    result={stage:{b:distance_witness(candidate,b,time_limit=10) for b in 'XZ'}
            for stage,candidate in [('grown',c),('final',final)]}
    example=make_anchored_escape_example(kind=kind)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(example.circuit)
    explanations=noisy.explain_detector_error_model_errors(
        dem_filter=stim.DetectorErrorModel('error(1) L0'),reduce_to_one_representative_error=False)
    result['physical_explanations']=[str(e) for e in explanations]
    (out/f'fault_location_{kind}.json').write_text(json.dumps(result,indent=2)+'\n')
