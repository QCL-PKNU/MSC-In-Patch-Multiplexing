"""Exploratory diagnostics; passing means the audit ran, not escape acceptance."""
import collections
import json
import os
from pathlib import Path

import pytest
import sinter
import stim
import gen
from cultiv._construction._anchored_graft import make_anchored_graft_candidate
from cultiv._construction._positioned_escape import SiteFrame, make_positioned_escape
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler, _DemError


@pytest.mark.parametrize('kind', ['corner', 'edge', 'interior'])
def test_probe(kind):
    root = Path(__file__).resolve().parents[1]
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    if kind == 'corner':
        circuit = make_positioned_escape(dcolor=3, dsurface=15, frame=SiteFrame()).connected_circuit()
        static = {}
    else:
        origin,order,seed,extent = ((7+5j,'random',0,'local') if kind=='edge' else (9-1j,'long',2,'to_boundaries'))
        c = make_anchored_graft_candidate(dcolor=3, dsurface=15, frame=SiteFrame(origin=origin),
            local_policy='bulk_only',check_order=order,order_seed=seed,seam_extent=extent)
        static = c.diagnose()
        static['data_check_degrees'] = {b:dict(collections.Counter(
            sum(b==bb and q in qs for bb,qs in c.all_checks) for q in c.data)) for b in 'XZ'}
        circuit = stim.Circuit.from_file(str(root/'.collab/checks/20261122-230308-719433/pytest'/f'anchored_connected_{kind}.stim'))
    noisy = gen.NoiseModel.uniform_depolarizing(0.0001).noisy_circuit_skipping_mpp_boundaries(circuit)
    dem = noisy.detector_error_model()
    coords = dem.get_detector_coordinates()
    counts = collections.Counter()
    examples = {}
    for inst in dem.flattened():
        if inst.type != 'error': continue
        err = _DemError.from_error_instruction(inst)
        labels = sorted(int(coords[d][4]) if len(coords[d])>4 else -9 for d in err.det_set)
        key = str(labels)
        counts[key] += 1
        examples.setdefault(key,str(inst))
    result = dict(kind=kind,static=static,detectors=dem.num_detectors,error_patterns=dict(counts),examples=examples)
    try:
        dec = CompiledDesaturationSampler.from_task(sinter.Task(circuit=noisy,detector_error_model=dem))
        result['virtual_nodes'] = dec.num_dets-dem.num_detectors-1
        result['postselected'] = len(dec.postselected_detectors)
        result['zero_syndrome'] = [float(v) for v in dec.decode_det_set(set())]
        result['sample'] = str(dec.sample(128))
    except Exception as ex:
        result['decoder_error'] = repr(ex)
    (out/f'probe_{kind}.json').write_text(json.dumps(result,indent=2)+'\n')
