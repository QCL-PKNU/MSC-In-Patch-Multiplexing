"""Finish the finite preparation-cover search with the existing physical audit.

These are research acceptance checks: a rejected candidate fails its test.
Changing protection placement does not authorize a new measurement family,
decoder, hardware allocation, or post-data verification stage.
"""
import hashlib
from itertools import product
import json

import pytest

from test_ic_direct_escape_completion_20261208 import ROOT, minimum_covers


OUT = ROOT / 'code/docs/ic_direct_escape_resume_20261209'
OLD = ROOT / 'code/docs/ic_direct_escape_existing_structure_20261208'
KEY = 'd5_D15_j0119'
EDGES = ((9+1j, 10+2j), (10-2j, 10+0j), (12-4j, 13-3j))
COVERS = {
    ''.join(map(str, bits)): tuple(edge[bit] for edge, bit in zip(EDGES, bits))
    for bits in product((0, 1), repeat=3)
}
PREVIOUS_VARIANTS = {
    '000': 'syndrome_root',
    '100': 'swap_d292_syndrome_root',
    '101': 'logical_pairs_syndrome_root',
}
REMAINING = sorted(set(COVERS) - set(PREVIOUS_VARIANTS))


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2) + '\n')


def xy(points):
    return [[q.real, q.imag] for q in sorted(points, key=lambda q: (q.real, q.imag))]


def test_search_inventory(monkeypatch):
    """Record all eight covers, the three prior audits, and exact source bytes."""
    import test_ic_inplace_encoded_site_circuit_20261208 as snapshots

    assert {frozenset(c) for c in COVERS.values()} == {
        frozenset(c) for c in minimum_covers(set(EDGES), set())
    }
    old = []
    for code, variant in PREVIOUS_VARIANTS.items():
        path = OLD / variant / KEY / 'audit.json'
        row = json.loads(path.read_text())
        prep = row['preparation']
        protection = prep['attempts'][0]['protection'] if 'attempts' in prep else prep['protection']
        roots = {complex(*p) for p in protection['protected_roots']}
        assert roots == set(COVERS[code]) | {12-2j}
        assert protection['added_data'] == 16
        old.append(dict(cover=code, variant=variant, path=str(path.relative_to(ROOT)),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        single_faults=row['audit']['single_faults']))
    monkeypatch.setattr(snapshots, 'OUT', OUT)
    snapshot = snapshots.source_snapshot()
    save(OUT / 'CONSTRAINTS.json', dict(
        date='2026-12-09', case=KEY, source_snapshot=snapshot,
        user_constraint='existing measurement structure only',
        post_data_cat_verification_added=False,
        frozen_contract='code/docs/ic_inplace_direct_escape_20261208/contract.json',
        measurement_family='unchanged two-ancilla flagged parity',
        protected_blocks=4, repetition_distance=5, added_protection_data=16,
        routing_options=dict(syndrome_root_only=True), round_options={},
        acceptance_criterion='misdecoded == undetected == opposite_observable_collisions == 0',
        decoder_and_noise_unchanged=True, noise_probability=0.0001,
        covers={code: xy(roots) for code, roots in COVERS.items()},
        previous_audits=old, remaining_covers=REMAINING,
        scope='Eight minimum covers for one preparation pattern and one routing heuristic; not a general impossibility search.',
        new_sites_adopted=0,
    ))


@pytest.mark.parametrize('code', REMAINING)
def test_remaining_cover(code, monkeypatch):
    import test_ic_direct_escape_existing_preparation_20261208 as preparation
    import test_ic_direct_escape_existing_structure_20261208 as physical
    import test_ic_inplace_encoded_site_circuit_20261208 as snapshots

    variant = f'cover_{code}'
    # Redirect every write; original circuits, reports and source snapshots stay intact.
    monkeypatch.setattr(preparation, 'OUT', OUT / 'preparation')
    monkeypatch.setitem(preparation.COVERS, variant, COVERS[code])
    monkeypatch.setattr(physical, 'OUT', OUT / 'physical')
    monkeypatch.setattr(snapshots, 'OUT', OUT)
    physical.run_candidate(
        KEY, variant,
        preparation_factory=lambda key: preparation.prepare_alternate_roots(key, variant),
        routing_options=dict(syndrome_root_only=True),
    )
