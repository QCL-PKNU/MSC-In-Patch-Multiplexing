"""Recount actual million-run layouts by their initial d3 IC support."""
from collections import Counter
import csv

import ic_site_atlas_20261126 as atlas
from test_ic_site_atlas_final_report_20261126 import CASES, verify_case

OUT = atlas.OUT / 'seed_location_report'


def boundary_contacts(points, D):
    limit = 2 * (D - 1)
    contacts = set()
    for q in points:
        u, v = q.real - q.imag, q.real + q.imag
        if 0 <= v <= limit:
            if u == 0: contacts.add('u0')
            if u == limit: contacts.add('uL')
        if 0 <= u <= limit:
            if v == 0: contacts.add('v0')
            if v == limit: contacts.add('vL')
    return sorted(contacts)


def location(contacts):
    return {0:'interior', 1:'edge', 2:'corner'}[len(contacts)]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_recount_actual_seed_locations():
    d3 = atlas.make_inject_and_cultivate_chunks_d3(style='unitary')
    d5 = atlas.make_inject_and_cultivate_chunks_d5(style='unitary')
    seed_support = atlas._chunk_qubits(d3)
    assert atlas._chunk_qubits(d5[:len(d3)]) == seed_support
    for a, b in zip(d3, d5):
        assert a.circuit == b.circuit and a.q2i == b.q2i
    summaries, positions, evidence = [], [], []
    for d, D in CASES:
        case = verify_case(d, D)
        start_counts, full_counts, transitions = Counter(), Counter(), Counter()
        layout = case['manifest']['layout']
        for i, s in enumerate(layout):
            frame = atlas.SiteFrame(origin=complex(*s['origin_xy']),
                x_axis=1j**s['turn'], reflected=s['reflected'])
            start = {frame(q) for q in seed_support}
            full = {complex(*q) for q in s['support_xy']}
            assert start <= full
            start_contacts = boundary_contacts(start, D)
            full_contacts = boundary_contacts(full, D)
            start_kind, full_kind = location(start_contacts), location(full_contacts)
            assert full_kind == s['location_class']
            assert set(start_contacts) <= set(full_contacts)
            start_counts[start_kind] += 1
            full_counts[full_kind] += 1
            transitions[(full_kind, start_kind)] += 1
            positions.append(dict(d=d, D=D, site=i,
                x=s['origin_xy'][0], y=s['origin_xy'][1],
                quarter_turns=s['turn'], reflected=s['reflected'],
                initial_d3_location=start_kind, full_IC_location=full_kind,
                initial_d3_boundaries=' '.join(start_contacts),
                full_IC_boundaries=' '.join(full_contacts),
                initial_d3_support_xy=atlas.cmp.xy(start),
                full_IC_support_xy=s['support_xy']))
        row = case['summary']
        assert sum(start_counts.values()) == row['N']
        summaries.append(dict(d=d, D=D, N=row['N'],
            initial_d3_corner=start_counts['corner'], initial_d3_edge=start_counts['edge'],
            initial_d3_interior=start_counts['interior'],
            full_IC_corner=full_counts['corner'], full_IC_edge=full_counts['edge'],
            full_IC_interior=full_counts['interior'],
            shots=row['shots'], single_IC_pass_probability=row['single_IC_pass_probability'],
            at_least_one_IC_passed=row['at_least_one_IC_passed'], IC_supply_probability=row['IC_supply_probability'],
            final_accepted=row['final_accepted'], final_acceptance=row['final_acceptance'],
            conditional_Escape_acceptance=row['conditional_Escape_acceptance'],
            accepted_errors=row['accepted_errors'], geometry_upper_bound=row['geometry_upper_bound'],
            experiment=row['experiment']))
        evidence.append(dict(d=d,D=D,
            full_to_initial_classification={f'{a}->{b}':n for (a,b),n in transitions.items()},
            initial_corner_count=start_counts['corner'],
            raw_million_trials_reaggregated=True, manifest_and_source_hashes_checked=True))
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv(OUT/'summary.csv', summaries)
    write_csv(OUT/'selected_positions.csv', positions)
    atlas.write(OUT/'report.json', dict(rows=summaries,evidence=evidence,
        initial_location_definition='Number of final data-patch boundary segments touched by the entire initial d3 IC support: 2=corner, 1=edge, 0=interior.',
        full_IC_definition='Old classification using all qubits activated through the full d3 or d5 IC.',
        data='Reclassification and reaggregation of the same six completed million-trial runs; no new shots or changed circuits.',
        capacity_scope='Maximum over the discovered, audited IC-to-Escape witnesses on the unchanged allocation; not a global maximum.',
        missing_original_d5_corners='The original d5 corner placements are still excluded by the unchanged hardware. This recount does not add them.',
        simulation='Clifford/Y proxy, p=1e-4, final gap>=20, ideal zero-duration loser cleanup.'))
