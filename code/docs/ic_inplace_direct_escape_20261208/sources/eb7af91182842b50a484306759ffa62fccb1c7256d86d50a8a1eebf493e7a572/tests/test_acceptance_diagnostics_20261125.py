"""Attribute size-dependent rejection in unchanged default Escape circuits.

Diagnostic DEM samples are separate from the published 100-shot experiment.
No postselection condition, physical gate, or previous result is changed.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
from cultiv._decoding._shared_qubit_sampler import _ic_measurement_count, _split_tick_index


@pytest.mark.parametrize('D', [15, 19, 23])
@pytest.mark.parametrize('kind', ['corner', 'edge', 'interior'])
def test_rejection_sources(D, kind):
    e = make_direct_graft_escape(kind=kind, dsurface=D)
    root = Path(__file__).resolve().parents[1]
    audit = json.loads((root/'code/docs/current_escape_audit_20261125.json').read_text())
    prior = next(r for r in audit['structures'] if (r['kind'], r['D'], r['turn']) == (kind, D, 0))
    assert hashlib.sha256(str(e.circuit).encode()).hexdigest() == prior['circuit_sha256']
    c = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(e.circuit).flattened()
    split = _split_tick_index(c, _ic_measurement_count(e.ic_chunks))
    n_ic = c[:split+1].num_detectors
    decoder = AnchoredDesaturationDecoder(c)
    coords = decoder.dem.get_detector_coordinates()
    cats = {}
    for d in decoder.compiled.postselected_detectors:
        if d < n_ic:
            cat = 'IC'
        elif len(coords[d]) <= 4 or coords[d][4] == -9:
            cat = 'flag_or_initialization'
        elif int(coords[d][4]) in (0, 4):
            cat = 'red_X_or_green_Z'
        else:
            cat = 'extra_logical_pair_rule'
        cats.setdefault(cat, []).append(d)
    # Identify physical detector definitions: singleton records, repeated
    # comparisons, and all detector coordinates are retained for inspection.
    defs = {}
    m = d = tick = 0
    for inst in c:
        if inst.name == 'DETECTOR':
            if d in decoder.compiled.postselected_detectors:
                defs[d] = dict(coords=coords[d], tick=tick,
                    measurement_record_terms=len(inst.targets_copy()),
                    absolute_measurement_records=[m+t.value for t in inst.targets_copy()])
            d += 1
        else:
            one = __import__('stim').Circuit()
            one.append(inst)
            m += one.num_measurements
            tick += inst.name == 'TICK'
    # Sum independent DEM mechanism probabilities as a first-order diagnostic;
    # it is not itself a discard probability or an exclusive cause assignment.
    hazard = Counter()
    cat_of = {d: cat for cat, ds in cats.items() for d in ds}
    for inst in decoder.dem.flattened():
        if inst.type != 'error':
            continue
        hit = {cat_of[t.val] for t in inst.targets_copy()
               if t.is_relative_detector_id() and t.val in cat_of}
        if 'IC' not in hit:
            for cat in hit:
                hazard[cat] += inst.args_copy()[0]
            if hit:
                hazard['escape_union'] += inst.args_copy()[0]
    shots = 20000
    totals = Counter()
    rng = decoder.dem.compile_sampler(seed=202611250000+D+100*('corner','edge','interior').index(kind))
    for _ in range(shots//1000):
        det, _, _ = rng.sample(1000)
        ic_pass = ~det[:, :n_ic].any(axis=1)
        keep = ~det[:, sorted(decoder.compiled.postselected_detectors)].any(axis=1)
        assert not (keep & ~ic_pass).any()
        totals['IC_pass'] += int(ic_pass.sum())
        totals['accepted'] += int(keep.sum())
        for cat, ds in cats.items():
            if cat != 'IC':
                totals[cat] += int((ic_pass & det[:, ds].any(axis=1)).sum())
    row = dict(D=D, kind=kind, canonical_turn=0, noise=.0001,
        unchanged_audited_circuit_sha256=prior['circuit_sha256'],
        num_detectors=c.num_detectors, num_IC_detectors=n_ic,
        num_postselected=len(decoder.compiled.postselected_detectors),
        postselection_counts={cat:len(ds) for cat,ds in cats.items()},
        postselection_definitions_by_category={cat:[defs[d] for d in sorted(ds)] for cat,ds in cats.items()},
        non_IC_first_order_hazard=dict(hazard),
        diagnostic_DEM_shots=shots, diagnostic_counts=dict(totals),
        conditional_escape_acceptance=totals['accepted']/totals['IC_pass'],
        conditional_failure_by_category={cat:totals[cat]/totals['IC_pass'] for cat in cats if cat!='IC'},
        failure_categories_may_overlap=True,
        scope='separate DEM diagnostic; not a rerun or replacement of the original 100 trials')
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/f'rejection_{kind}_D{D}.json').write_text(json.dumps(row, indent=2)+'\n')
