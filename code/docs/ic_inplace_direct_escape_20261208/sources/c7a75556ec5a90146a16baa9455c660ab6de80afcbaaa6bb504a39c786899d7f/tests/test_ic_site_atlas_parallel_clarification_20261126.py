"""Audit the exact million-run prefixes, corner labels, and loser reuse."""
from collections import Counter
import json

import gen
import pytest
import stim
import ic_site_atlas_20261126 as atlas
import test_ic_site_atlas_million_20261126 as runs
from cultiv._construction._positioned_escape import make_positioned_escape_branches, make_positioned_escape


def touched(support, D):
    L = D - 1
    uv = [((q.real-q.imag)/2, (q.real+q.imag)/2) for q in support]
    return [name for name, axis, value in [('u0', 0, 0), ('uL', 0, L), ('v0', 1, 0), ('vL', 1, L)]
            if any(p[axis] == value and 0 <= p[1-axis] <= L for p in uv)]


@pytest.mark.parametrize('d,D', [(d,D) for d in (3,5) for D in (15,19,23)])
def test_exact_experiment_parallel_and_reuse(d, D):
    folder = atlas.OUT / f'd{d}_D{D}'
    pointer = json.loads((folder/'selected_experiment.json').read_text())
    manifest_path = atlas.ROOT / pointer['experiment'] / 'manifest.json'
    assert runs.sha(manifest_path) == pointer['manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    examples, evidence = runs.load_examples(d, D, dict(selected=manifest['layout']))
    assert evidence == manifest['evidence_sha256']
    noise = gen.NoiseModel.uniform_depolarizing(manifest['p'])
    branches = make_positioned_escape_branches(examples,
        allocation=atlas.cmp.existing_allocation(D), noise_model=noise)
    assert atlas.cmp.digest(branches.prefix) == manifest['prefix_sha256']
    assert [atlas.cmp.digest(c) for c in branches.single_circuits] == manifest['single_sha256']
    coords = {i:complex(*xy[:2]) for i,xy in branches.prefix.get_final_qubit_coordinates().items()}
    q2i = {q:i for i,q in coords.items()}
    supports = [{q2i[complex(*q)] for q in s['support_xy']} for s in manifest['layout']]
    owner = {}
    for i,support in enumerate(supports):
        assert not owner.keys() & support
        owner.update({q:i for q in support})
    standalone = noise.noisy_circuit_skipping_mpp_boundaries(atlas.cmp.prefix(d))
    expected = atlas.cmp.qubit_operation_traces(standalone)
    actual = atlas.cmp.qubit_operation_traces(branches.prefix)
    canonical_coords = atlas.cmp.prefix(d).get_final_qubit_coordinates()
    for s,e,support in zip(manifest['layout'],examples,supports):
        mapping = {i:q2i[e.frame(complex(*xy[:2]))] for i,xy in canonical_coords.items()}
        assert set(mapping.values()) == support
        for q,trace in expected.items():
            assert actual[mapping[q]] == [(t,name,args,tuple(mapping[k] for k in qs))
                for t,name,args,qs in trace]
    assert set(owner) <= actual.keys()
    # The shared noise model also idles unused physical indices. They must
    # have no gates or couplings to any IC; this is not an extra IC support.
    idle_only = set(actual)-set(owner)
    for q in idle_only:
        assert all(name == 'DEPOLARIZE1' and qs == (q,)
                   for _,name,_,qs in actual[q])
    busy = set()
    cx_pairs = 0
    for op in branches.prefix.flattened():
        if op.name == 'TICK':
            busy.clear()
        if op.name == 'CX':
            ts = op.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                a,b = a.value,b.value
                assert a not in busy and b not in busy
                assert owner[a] == owner[b]
                assert abs(coords[a]-coords[b]) == 1
                busy.update((a,b))
                cx_pairs += 1
    detector_only = stim.Circuit()
    for op in branches.prefix:
        if op.name != 'OBSERVABLE_INCLUDE':
            detector_only.append(op)
    dem = detector_only.detector_error_model(allow_gauge_detectors=False)
    det_owner = {i:int(xy[5]) for i,xy in dem.get_detector_coordinates().items()}
    for op in dem.flattened():
        if op.type == 'error':
            assert len({det_owner[t.val] for t in op.targets_copy() if t.is_relative_detector_id()}) <= 1
    details = []
    for i,(s,support) in enumerate(zip(manifest['layout'], supports)):
        reset_targets = {t.value for op in branches.reset_losers[i] for t in op.targets_copy()}
        assert all(op.name == 'R' for op in branches.reset_losers[i])
        assert reset_targets == set(owner)-support
        assert not reset_targets & support
        suffix_targets = {t.value for op in branches.suffixes[i].flattened()
            if op.name not in ('QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','MPP')
            for t in op.targets_copy() if t.is_qubit_target}
        boundaries = touched({coords[q] for q in support},D)
        assert s['location_class'] == {0:'interior',1:'edge',2:'corner'}[len(boundaries)]
        details.append(dict(site=i,origin_xy=s['origin_xy'],location=s['location_class'],
            touched_boundaries=boundaries,loser_reset_qubits=len(reset_targets),
            loser_qubits_used_by_escape=len(reset_targets & suffix_targets)))
    inventory = json.loads((folder/'atlas_packing.json').read_text())
    corners = [s for s in inventory['sites'] if s['location_class']=='corner']
    reference = make_positioned_escape(dcolor=d,dsurface=D,frame=atlas.SiteFrame(),
        r_growing=d,r_end=2)
    allocation = atlas.cmp.existing_allocation(D)
    result = dict(d=d,D=D,N=len(supports),prefix_matches_million_manifest=True,
        full_noisy_gate_traces_match_standalone=True,ticks=branches.prefix.num_ticks,
        CX_pairs=cx_pairs,idle_only_unoccupied_qubits=len(idle_only),no_simultaneous_CX_collision=True,
        no_cross_site_detector_error_terms=True,reset_excludes_entire_winner_IC=True,
        selected=details,corner_frame_count=len(corners),
        corner_frame_status_counts=dict(Counter(s['status'] for s in corners)),
        original_corner_IC_missing_xy=atlas.cmp.xy(atlas.cmp.footprint(d)-allocation),
        original_corner_whole_escape_missing_xy=atlas.cmp.xy(reference.required_qubits-allocation),
        scope='Existing independent depolarizing model; ideal zero-duration loser cleanup; no added hardware.')
    atlas.write(atlas.OUT/'parallel_clarification'/f'd{d}_D{D}.json',result)
