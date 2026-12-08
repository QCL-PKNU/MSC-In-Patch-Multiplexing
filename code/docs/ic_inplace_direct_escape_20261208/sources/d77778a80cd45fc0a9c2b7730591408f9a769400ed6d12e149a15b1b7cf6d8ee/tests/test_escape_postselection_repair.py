"""Repair audit: unchanged physical circuit and complete detector information.

The old circuits are immutable snapshots, not a second implementation sharing
the repaired flow builder. Checks include logical channels and actual MWPM.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import stim
import gen

from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._anchored_graft import _add
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index
from test_current_escape_audit import (
    strip_coords,
    test_current_physical_structure as _physical,
    test_complete_escape_preserves_xyz_logical_channel as _channel,
    test_current_default_single_error_decode as _faults,
)

ROOT=Path(__file__).resolve().parents[1]
BASELINE=ROOT/'code/docs/escape_postselection_fix_20261125/baseline'


def record(name,row):
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/(name+'.json')).write_text(json.dumps(row,indent=2)+'\n')


def detector_basis(circuit):
    measurements=0
    pivots={}
    for inst in circuit.flattened():
        if inst.name=='DETECTOR':
            row=0
            for t in inst.targets_copy():
                assert t.is_measurement_record_target
                assert 0<=measurements+t.value<measurements
                row^=1<<(measurements+t.value)
            _add(row,pivots)
        else:
            one=stim.Circuit()
            one.append(inst)
            measurements+=one.num_measurements
    return pivots


@pytest.mark.parametrize('D',[15,19,23])
@pytest.mark.parametrize('kind',['corner','edge','interior'])
def test_physics_and_detection_preserved(D,kind):
    old=stim.Circuit((BASELINE/f'{kind}_D{D}.stim').read_text())
    new=make_direct_graft_escape(kind=kind,dsurface=D).circuit
    assert strip_coords(old)==strip_coords(new)
    a,b=detector_basis(old),detector_basis(new)
    union=dict(a)
    for row in b.values():_add(row,union)
    assert len(a)==len(b)==len(union)
    # Stim text rounds detector centroids. Exact non-coordinate operations
    # are checked above; compare corner annotations in the frozen text format.
    if kind=='corner':assert str(old)==str(new)
    for turn in range(4):_physical(D,kind,turn)
    _channel(D,kind)
    record(f'repair_equivalence_{kind}_D{D}',dict(
        D=D,kind=kind,physical_gates_and_observable_identical=True,
        detector_rowspace_identical=True,old_detector_rank=len(a),
        new_detector_rank=len(b),old_detectors=old.num_detectors,
        new_detectors=new.num_detectors,verified_rotations=4,
        old_sha256=hashlib.sha256(str(old).encode()).hexdigest(),
        new_sha256=hashlib.sha256(str(new).encode()).hexdigest()))


@pytest.mark.parametrize('D',[15,19,23])
@pytest.mark.parametrize('kind',['corner','edge','interior'])
def test_faults_and_acceptance(D,kind):
    _faults(D,kind)
    e=make_direct_graft_escape(kind=kind,dsurface=D)
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit)
    decoder=AnchoredDesaturationDecoder(noisy)
    split=_split_tick_index(noisy.flattened(),_ic_measurement_count(e.ic_chunks))
    n_ic=noisy.flattened()[:split+1].num_detectors
    coords=decoder.dem.get_detector_coordinates()
    cats={}
    for d in decoder.compiled.postselected_detectors:
        cat=('IC' if d<n_ic else
             'flag_or_initialization' if len(coords[d])<=4 or coords[d][4]==-9 else
             'red_X_or_green_Z' if int(coords[d][4]) in (0,4) else
             'extra_logical_pair_rule')
        cats.setdefault(cat,[]).append(d)
    totals=Counter()
    rng=decoder.dem.compile_sampler(seed=202611250000+D+100*('corner','edge','interior').index(kind))
    for _ in range(20):
        det,obs,_=rng.sample(1000)
        ic_pass=~det[:,:n_ic].any(axis=1)
        keep,pred,gap=decoder.decode(det)
        assert np.isfinite(gap[keep]).all()
        assert not (keep & ~ic_pass).any()
        totals['IC_pass']+=int(ic_pass.sum())
        totals['accepted']+=int(keep.sum())
        totals['accepted_errors']+=int(np.count_nonzero(pred[keep]^obs[keep,0]))
        gap_keep=keep & (gap>=20)
        totals['gap20_accepted']+=int(gap_keep.sum())
        totals['gap20_errors']+=int(np.count_nonzero(pred[gap_keep]^obs[gap_keep,0]))
        for cat,ds in cats.items():
            if cat!='IC':totals[cat]+=int((ic_pass & det[:,ds].any(axis=1)).sum())
    record(f'repair_acceptance_{kind}_D{D}',dict(
        D=D,kind=kind,p=.0001,diagnostic_DEM_shots=20000,
        postselection_counts={cat:len(ds) for cat,ds in cats.items()},
        diagnostic_counts=dict(totals),
        conditional_escape_acceptance=totals['accepted']/totals['IC_pass'],
        scope='separate DEM samples; not the 100 actual multiplexed circuit trials'))
