"""Summarize the finite cover search and retain physical collision witnesses."""
import hashlib
import json

import gen
import numpy as np
import stim

from test_ic_direct_escape_resume_20261209 import KEY, OUT, ROOT, save


def test_cover_search_report():
    contract = json.loads((OUT / 'CONSTRAINTS.json').read_text())
    original = json.loads((ROOT / contract['frozen_contract']).read_text())['jobs'][KEY]['input']
    records = []
    sources = set()
    for code in sorted(contract['covers']):
        previous = next((r for r in contract['previous_audits'] if r['cover'] == code), None)
        path = ROOT / previous['path'] if previous else OUT / 'physical' / f'cover_{code}' / KEY / 'audit.json'
        raw = path.read_bytes()
        if previous:
            assert hashlib.sha256(raw).hexdigest() == previous['sha256']
        row = json.loads(raw)
        assert row['stage'] in ('single_site_passed', 'single_site_rejected'), row
        assert row['input'] == original
        assert row['post_data_cat_verification_added'] is False
        if not previous:
            assert row['source_snapshot'] == contract['source_snapshot']
            sources.add(row['source_snapshot'])
        circuit_path = path.with_name('circuit.stim')
        assert hashlib.sha256(circuit_path.read_bytes()).hexdigest() == row['circuit_sha256']
        audit = row['audit']
        counts = audit['single_faults']
        assert audit['ideal_256_passed']
        assert audit['complete_channel']['quantum_channel_preserved']
        assert row['passed'] == audit['passed'] == all(counts[k] == 0 for k in (
            'misdecoded', 'undetected', 'opposite_observable_collisions'))
        records.append(dict(cover=code, previous=bool(previous),
                            path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest(),
                            circuit_sha256=row['circuit_sha256'],
                            passed=row['passed'], single_faults=counts,
                            ticks=row['ticks'], round_measurements=row['round_measurements']))
    for identity in sources:
        folder = OUT / 'sources' / identity
        manifest = json.loads((folder / 'manifest.json').read_text())['source_sha256']
        for name, digest in manifest.items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    # A single canonical audit never adopts a site or its other winner branches.
    summary = dict(date='2026-12-09', case=KEY, scientific_task_complete=False,
                   IC_verified_sites=141, retained_direct_sites=39,
                   missing_validated_direct_sites=102, new_circuits_adopted=0,
                   new_physical_audits=5, all_eight_minimum_covers_audited=True,
                   single_site_passes=[r['cover'] for r in records if r['passed']],
                   scope=contract['scope'], acceptance_criterion=contract['acceptance_criterion'],
                   results=records, new_parallel_branches_verified=False, new_million_shots=False)
    save(OUT / 'STATUS.json', summary)


def test_new_candidate_fault_witness():
    """Reproduce collisions and sample actual misdecodes of the best new cover."""
    from cultiv._decoding._anchored_desaturation import AnchoredDesaturationDecoder
    from cultiv._decoding._desaturation_sampler import _DemError

    summary = json.loads((OUT / 'STATUS.json').read_text())
    record = min((r for r in summary['results'] if not r['previous']),
                 key=lambda r: (r['single_faults']['opposite_observable_collisions'],
                                r['single_faults']['misdecoded'], r['cover']))
    cp = (ROOT / record['path']).with_name('circuit.stim')
    assert hashlib.sha256(cp.read_bytes()).hexdigest() == record['circuit_sha256']
    noisy = gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(
        stim.Circuit(cp.read_text()))
    instructions = [i for i in noisy.detector_error_model().flattened() if i.type == 'error']
    faults = [_DemError.from_error_instruction(i) for i in instructions]
    seen = {}
    pairs = []
    for i, fault in enumerate(faults):
        old = seen.get(fault.det_set)
        if old is not None and faults[old].obs_mask != fault.obs_mask:
            pairs.append((old, i))
        seen[fault.det_set] = i
    assert len(faults) == record['single_faults']['terms']
    assert len(pairs) == record['single_faults']['opposite_observable_collisions']
    wrong = []
    decoded_terms = 0
    if record['single_faults']['misdecoded']:
        decoder = AnchoredDesaturationDecoder(noisy)
        required = min(12, record['single_faults']['misdecoded'])
        for start in range(0, len(faults), 1024):
            batch = faults[start:start+1024]
            dets = np.zeros((len(batch), decoder.dem.num_detectors), dtype=np.bool_)
            for i, fault in enumerate(batch):
                dets[i, list(fault.det_set)] = True
            keep, prediction, _ = decoder.decode(dets)
            actual = np.array([bool(f.obs_mask) for f in batch])
            wrong.extend(start + int(i) for i in np.flatnonzero(keep & (prediction ^ actual)))
            decoded_terms = start + len(batch)
            if len(wrong) >= required:
                break
        assert len(wrong) >= required
        wrong = wrong[:required]
    selected = stim.DetectorErrorModel()
    for i in sorted({i for pair in pairs for i in pair} | set(wrong)):
        selected.append(instructions[i])
    explanations = noisy.explain_detector_error_model_errors(
        dem_filter=selected, reduce_to_one_representative_error=True) if pairs or wrong else []
    save(OUT / 'fault_witness.json', dict(
        case=KEY, cover=record['cover'], scientific_accepted=False,
        source_circuit=str(cp.relative_to(ROOT)), circuit_sha256=record['circuit_sha256'],
        selection_rule='Fewest collision pairs, then fewest misdecoded terms, among the five new candidates.',
        collision_pairs=len(pairs), pairs=[[str(instructions[i]) for i in pair] for pair in pairs],
        full_audit_misdecoded=record['single_faults']['misdecoded'],
        sampled_misdecoded=len(wrong), decoded_terms_in_sample_search=decoded_terms,
        first_wrong=[str(instructions[i]) for i in wrong],
        explanations=[str(e) for e in explanations],
        scope='One representative physical fault per DEM term; not every realization of that term.',
    ))
