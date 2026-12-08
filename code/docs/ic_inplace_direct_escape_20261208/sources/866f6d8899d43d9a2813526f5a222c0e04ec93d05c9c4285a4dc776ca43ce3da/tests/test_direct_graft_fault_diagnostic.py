"""Classify whether failure is static, at growth, or in physical scheduling."""
import json
import os
from pathlib import Path
import gen
import pytest
import stim
from cultiv._construction._direct_graft import load_direct_graft_candidate,ablate_reference_graft
from cultiv._construction._anchored_graft import distance_witness,make_connected_candidate
from cultiv._construction._anchored_matchable import assign_seam_colors,make_parallel_candidate_round


@pytest.mark.parametrize('kind',['edge','interior'])
def test_direct_fault_classification(kind):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent/f'direct_fault_{kind}.json'
    candidate,init=load_direct_graft_candidate(kind)
    final=ablate_reference_graft(candidate)
    row={stage:{b:distance_witness(c,b,time_limit=10) for b in 'XZ'}
         for stage,c in [('hybrid',candidate),('final',final)]}
    out.write_text(json.dumps(row,indent=2)+'\n')
    colors,_=assign_seam_colors(candidate)
    circuit,parts=make_connected_candidate(candidate,init,rounds=3,
        round_factory=make_parallel_candidate_round,check_colors=colors,
        final_candidate=final,preserve_boundary_detectors=True)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    explanations=noisy.explain_detector_error_model_errors(
        dem_filter=stim.DetectorErrorModel('error(1) L0'),reduce_to_one_representative_error=False)
    row['explanations']=[str(e) for e in explanations]
    row['physical_parts']={k:dict(ticks=v.circuit.num_ticks,measurements=v.circuit.num_measurements)
                           for k,v in parts.items() if isinstance(v,gen.Chunk)}
    out.write_text(json.dumps(row,indent=2)+'\n')
