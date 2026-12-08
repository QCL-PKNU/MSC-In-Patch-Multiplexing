"""Recheck the requested patch itself, without an independently fixed grid."""
import itertools
import json
import math
import os
from pathlib import Path

import sinter

import gen
from cultiv import _ic_packing as geo
from cultiv._construction._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from cultiv._construction._fixed_boundary_graft_candidate import make_fixed_boundary_graft_candidate
from cultiv._construction._positioned_escape import SiteFrame, make_positioned_escape
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler


def _conflicts(code):
    xs = code.stabilizers.with_only_x_tiles().tiles
    zs = code.stabilizers.with_only_z_tiles().tiles
    return [(x.measure_qubit,z.measure_qubit) for x in xs for z in zs
            if len(x.data_set & z.data_set)%2]


def test_every_ic_position_has_commuting_grafted_and_final_patch():
    rows = []
    for d,D in itertools.product((3,5),(15,17,19,21,25)):
        hybrid = make_hybrid_color_surface_code(dcolor=d,dsurface=D,obs_location='right')
        final = make_post_escape_matchable_code(dcolor=d,dsurface=D)
        u0,u1,v0,v1 = geo.rectangle(geo.ic_sites(d))['bounds_uv']
        du,dv = math.floor(u1-u0)+1,math.floor(v1-v0)+1
        nx = math.floor((D-1-(u1-u0))/du)+1
        ny = math.floor((D-1-(v1-v0))/dv)+1
        entries = []
        for i,j in itertools.product(range(nx),range(ny)):
            frame = SiteFrame(origin=geo.physical(-u0+i*du,-v0+j*dv))
            stages = [c.with_transformed_coords(frame) for c in (hybrid,final)]
            for code in stages:
                code.verify()
                assert not _conflicts(code)
            entries.append({'grid_index':[i,j],'origin_xy':geo.xy(frame.origin),
                            'hybrid_anticommuting_pairs':0,'final_anticommuting_pairs':0})
        rows.append({'d1':d,'d2':D,'sites':len(entries),'placements':entries})
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'patch_only_all_positions.json').write_text(json.dumps({
        'scope':'entire Gidney grafted patch moves with IC; no independently fixed background checks',
        'outside_original_reference_domain':'permitted and must be accounted for',
        'rows':rows,
    },indent=2)+'\n')


def test_internal_site_conflict_is_overlay_not_doublets():
    rows = []
    for d,D,origin in [(3,15,9-1j),(5,19,13-1j)]:
        frame = SiteFrame(origin=origin)
        # Reference patch geometry, including all necessary protruding positions.
        domain = frozenset(complex(x,y) for x in range(-50,90) for y in range(-50,90))
        site = make_positioned_escape(dcolor=d,dsurface=D,frame=frame,
                                     allocation=domain,r_growing=d,r_end=2)
        assert not _conflicts(site.hybrid_code)
        assert not _conflicts(site.final_code)
        for chunk in site.escape_chunks:
            chunk.verify()
        ideal = site.connected_circuit()
        ds,obs = ideal.compile_detector_sampler(seed=0).sample(256,separate_observables=True)
        assert not ds.any() and not obs.any()
        noisy = gen.NoiseModel.uniform_depolarizing(.001).noisy_circuit_skipping_mpp_boundaries(ideal)
        before = noisy.copy()
        dem = noisy.detector_error_model(decompose_errors=True,ignore_decomposition_failures=True)
        decoder = CompiledDesaturationSampler.from_task(sinter.Task(circuit=noisy,detector_error_model=dem))
        virtual = decoder.gap_circuit.num_detectors-noisy.num_detectors-1
        assert virtual > 0
        assert noisy == before
        assert decoder.gap_circuit[:len(noisy)] == noisy
        appended = decoder.gap_circuit[len(noisy):]
        assert len(appended) == virtual+1
        assert all(inst.name=='DETECTOR' and not inst.targets_copy() for inst in appended)
        prediction,gap = decoder.decode_det_set(set())
        assert not prediction and gap >= 0

        # Reproduce the earlier counterexample, then locate every conflict.
        overlay = make_fixed_boundary_graft_candidate(dcolor=d,dsurface=D,frame=frame)
        bad = _conflicts(overlay.code)
        assert bad
        assert all((x in overlay.local_measure_qubits) != (z in overlay.local_measure_qubits)
                   for x,z in bad)
        rows.append({'d1':d,'d2':D,'origin_xy':geo.xy(origin),
                     'grafted_patch_anticommuting_pairs':0,'final_patch_anticommuting_pairs':0,
                     'reference_overlay_anticommuting_pairs':len(bad),
                     'all_overlay_conflicts_cross_local_graft_and_fixed_surface_grid':True,
                     'virtual_doublet_nodes':virtual,
                     'doublets_add_physical_gates_or_stabilizer_measurements':False,
                     'ideal_shots':256,'ideal_flips':0,
                     'matching_empty_syndrome_prediction':bool(prediction)})
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'internal_patch_doublet_recheck.json').write_text(json.dumps(rows,indent=2)+'\n')
