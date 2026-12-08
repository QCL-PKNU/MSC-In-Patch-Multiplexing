"""Reconcile the shown IC positions with their saved Escape protocol evidence.

This is a scope audit only: no new circuits, optimization, or Monte Carlo runs.
Existing positive Escape flags do not imply the requested direct-to-D protocol.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'code/docs'
OUT = DOCS / 'ic_escape_scope_audit_20261208'
KINDS = ('corner', 'edge', 'interior')
EXPECTED = {
    (3, 15): (4, 4, 0, 13, 3, 0),
    (3, 19): (4, 0, 2, 27, 8, 0),
    (3, 23): (4, 8, 0, 37, 8, 0),
    (5, 15): (4, 0, 0, 0, 0, 5),
    (5, 19): (4, 0, 1, 0, 0, 7),
    (5, 23): (4, 0, 0, 0, 0, 13),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def paths(d, D):
    if d == 5:
        layout = DOCS / f'ic_d5_transport_layout_20261207/layouts/d5_D{D}.json'
        folder = DOCS / f'ic_d5_transport_complete_20261207/d5_D{D}'
        return layout, folder, folder / 'ic_million.json'
    if D == 19:
        layout = DOCS / 'ic_d3_d19_inward_20261207/layouts/d3_D19.json'
        folder = DOCS / 'ic_d3_d19_inward_20261207/d3_D19'
        return layout, folder, folder / 'ic_million.json'
    return (
        DOCS / f'ic_edge_first_layout_20261207/d3_D{D}.json',
        DOCS / f'ic_regular_escape_combined_20261207/d3_D{D}',
        DOCS / f'ic_edge_first_validation_20261207/d3_D{D}/ic_million.json',
    )


def test_current_escape_scope():
    picture_path = DOCS / 'ic_only_layout_review_20261207/geometry.json'
    picture_manifest = read(picture_path.with_name('manifest.json'))
    cases = read(picture_path)
    hashes = {}
    def record(path):
        key = str(path.relative_to(ROOT))
        hashes[key] = sha(path)
        return hashes[key]
    record(Path(__file__))
    record(picture_path)
    record(picture_path.with_name('manifest.json'))
    summaries, details = [], []
    for case in cases:
        d, D = case['d'], case['D']
        lp, folder, ip = paths(d, D)
        layout, ic = read(lp), read(ip)
        bp = folder / 'branch_validation.json'
        br = read(bp)
        for path in (lp, ip):
            assert record(path) == picture_manifest['source_sha256'][str(path.relative_to(ROOT))]
        assert ic['layout_sha256'] == br['layout_sha256'] == sha(lp)
        assert ic['physical_sites'] == layout['layout']['selected']
        record(bp)
        trials_path = folder / 'branch_trials.npz'
        assert record(trials_path) == br['trials_sha256']
        n = len(case['sites'])
        assert n == len(layout['layout']['selected']) == len(br['sites']) == br['N']
        assert br['completed'] and br['all_sites_escape_validated']
        assert ic['shots'] == 1_000_000 and br['adaptive_trials'] == 10_000
        with np.load(trials_path) as trials:
            winners = trials['winners']
            assert len(winners) == 10_000
            assert np.all(trials['tested'])
            assert np.all(winners >= 0)
            assert np.all(trials['passes'][winners, np.arange(len(winners))])
            accepted = int(trials['kept'].sum())
        direct = Counter()
        local = post_transfer = pre_transfer = 0
        for position, selected, branch in zip(case['sites'], layout['layout']['selected'], br['sites']):
            assert {k:v for k,v in position.items() if k != 'location'} == selected
            assert selected['index'] == branch['index']
            assert selected['job'] == branch['job']
            assert selected['origin_xy'] == branch['origin_xy']
            assert selected['turn'] == branch['turn']
            assert selected['reflected'] == branch['reflected']
            jp = folder / 'jobs' / f"{selected['job']:04d}.json"
            job = read(jp)
            assert record(jp) == br['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            cp = jp.with_suffix('.stim')
            assert record(cp) == branch['canonical_circuit_evidence_sha256']
            canonical = str(stim.Circuit(cp.read_text())).encode()
            assert hashlib.sha256(canonical).hexdigest() == job['circuit_sha256']
            assert job['completed'] and job['passed'] and job['audit']['passed'] and branch['passed']
            cert = job['audit']['complete_channel']
            assert cert['quantum_channel_preserved'] and all(cert[b]['preserved'] for b in 'XYZ')
            faults = job['audit']['single_faults']
            assert all(faults[k] == 0 for k in ('misdecoded', 'undetected', 'opposite_observable_collisions'))
            for flag in ('ideal_256_shots', 'full_prefix_matches_frozen_IC_run',
                         'projected_full_DEM_equals_single', 'no_cross_IC_fault_terms'):
                assert branch[flag]
            assert branch['max_probability_delta'] < 1e-12
            protocol = job.get('selected_protocol', 'previous_direct_graft')
            geometry = job.get('geometry', {})
            intermediate = None
            after_transfer = False
            if protocol == 'previous_direct_graft':
                assert not geometry
                construction = job['construction']
                if position['location'] == 'corner':
                    assert construction.get('original_corner_reference') or construction.get('baseline_kind') == 'corner'
                else:
                    assert 'first_recipe' in construction or construction.get('baseline_kind') in ('edge','interior')
                    if 'grown' in construction:
                        assert construction['grown']['target_distance'] == D
                assert branch['winner_IC_data_never_reset']
                category = 'direct_in_place_to_D'
                direct[position['location']] += 1
            elif protocol == 'pre_graft_encoded_state_transport':
                category = 'state_transfer_before_graft'
                assert geometry['physical_encoded_state_transport_before_graft']
                assert not geometry['original_graft_at_IC_location']
                assert branch['deformation_lifecycle']['physical_transport_before_graft']
                pre_transfer += 1
            else:
                category = 'local_L_escape_then_deformation'
                intermediate = geometry['intermediate_size']
                assert geometry['original_graft_and_ablation_unchanged']
                assert intermediate < D
                assert geometry['boundary_growth_stages']
                assert branch['deformation_lifecycle']['original_IC_and_Gidney_prefix_exact']
                local += 1
                after_transfer = bool(geometry.get('surface_transfer_steps')) or bool(geometry.get('routing'))
                post_transfer += int(after_transfer)
            details.append(dict(
                d=d, D=D, site=branch['site'], index=selected['index'], job=selected['job'],
                location=position['location'], origin_xy=json.dumps(selected['origin_xy']),
                turn=selected['turn'], reflected=selected['reflected'],
                saved_protocol=protocol, category=category,
                direct_in_place_to_D=(category == 'direct_in_place_to_D'),
                intermediate_L=intermediate, post_graft_state_transfer=after_transfer,
                saved_XYZ_and_single_fault_audits_passed=True,
                saved_parallel_branch_audit_passed=True,
                job_evidence=str(jp.relative_to(ROOT)),
                canonical_circuit=str(cp.relative_to(ROOT))))
        actual = tuple(direct[k] for k in KINDS) + (local, post_transfer, pre_transfer)
        assert actual == EXPECTED[d,D]
        direct_total = sum(direct.values())
        assert direct_total + local + pre_transfer == n
        summaries.append(dict(
            d=d, D=D, IC_sites=n, direct_corner=direct['corner'],
            direct_edge=direct['edge'], direct_interior=direct['interior'],
            direct_total=direct_total, local_L_deformation_sites=local,
            post_graft_transfer_subset=post_transfer,
            pre_graft_transfer_sites=pre_transfer,
            requested_direct_route_not_used=n-direct_total,
            saved_Escape_shots=br['adaptive_trials'], saved_accepted=accepted,
            all_sites_use_requested_direct_route=direct_total == n))
    assert sum(r['IC_sites'] for r in summaries) == 141
    assert sum(r['direct_total'] for r in summaries) == 39
    assert sum(r['requested_direct_route_not_used'] for r in summaries) == 102
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('summary', summaries), ('sites', details)):
        with (OUT / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        date='2026-12-08',
        scope='Current six IC-only diagrams; frozen Escape evidence reclassified by requested direct-in-place-to-D architecture.',
        original_evidence_changed=False, new_circuit_simulations=False,
        evidence_hashes_reconciled=True,
        requested_direct_architecture_complete=False,
        direct_sites=39, other_protocol_sites=102,
        notes=[
            'Direct labels identify circuit architecture, not a proof of code or circuit distance D.',
            'Prior channel/single-fault/branch audits are checked for provenance, not rerun.',
            'Local-L and transport routes are excluded from direct completion despite their positive saved audit flags.',
            'Only the currently displayed coordinates are counted; older layouts are not substituted.',
            'Stored simulation scope: Clifford/Y proxy, independent depolarizing noise, ideal zero-duration loser resets.',
        ], source_sha256=hashes, cases=summaries), indent=2) + '\n')

