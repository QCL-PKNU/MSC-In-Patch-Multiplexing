"""Explain remaining raw syndrome collisions using actual physical gate faults."""
import json
import os
from pathlib import Path
import gen
import stim
from cultiv._decoding._desaturation_sampler import _DemError


def test_three_boundary_collision_locations():
    circuit=stim.Circuit.from_file(os.environ['THREE_CIRCUIT'])
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circuit).flattened()
    faults=[_DemError.from_error_instruction(i) for i in noisy.detector_error_model().flattened() if i.type=='error']
    seen={};rows=[]
    for f in faults:
        if f.det_set in seen and seen[f.det_set].obs_mask!=f.obs_mask:
            a=seen[f.det_set];filter_dem=stim.DetectorErrorModel()
            filter_dem.append(a.to_instruction());filter_dem.append(f.to_instruction())
            ex=noisy.explain_detector_error_model_errors(dem_filter=filter_dem,reduce_to_one_representative_error=True)
            rows.append(dict(syndrome=sorted(f.det_set),coordinates={d:noisy.get_detector_coordinates()[d] for d in f.det_set},
                             errors=[str(e) for e in ex]))
        seen[f.det_set]=f
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'three_collision_locations.json').write_text(json.dumps(rows,indent=2)+'\n')
