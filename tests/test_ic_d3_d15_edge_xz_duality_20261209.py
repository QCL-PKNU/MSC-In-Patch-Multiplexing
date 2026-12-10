"""Static X/Z comparison only; this does not certify a new Escape circuit."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from cultiv._construction._anchored_graft import SeamCheck, make_anchored_graft_candidate
from cultiv._construction._direct_graft import reserve_ablation_ancillas, protect_reference_bulk
from cultiv._construction._positioned_escape import SiteFrame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'code/docs/ic_d3_d15_edge_xz_duality_20261209'


def xy(points):
    return [[q.real, q.imag] for q in sorted(points, key=lambda q: (q.real, q.imag))]


def test_seam_only_xz_duality():
    sources = [Path(__file__), ROOT / 'code/src/cultiv/_construction/_anchored_graft.py',
               ROOT / 'code/src/cultiv/_construction/_direct_graft.py',
               ROOT / 'code/src/cultiv/_construction/_color_code.py']
    def read(relative):
        path = ROOT / relative
        sources.append(path)
        return json.loads(path.read_text())
    layout = read('code/docs/ic_inplace_direct_escape_20261208/contract.json')['layouts']['d3_D15']
    prior = read('code/docs/ic_d3_d15_edge_11_vs_15_20261209/comparison.json')
    recipe = read('code/docs/ic_regular_escape_combined_20261207/d3_D15/jobs/0028.json')['construction']['first_recipe']
    allocation = {complex(*q) for q in layout['allocation']}
    site = next(s for s in layout['sites'] if s['index'] == 75)
    candidate = make_anchored_graft_candidate(dcolor=3, dsurface=15,
        frame=SiteFrame(complex(*site['origin_xy'])), local_policy='reference', seam_extent='to_boundaries')
    base = protect_reference_bulk(reserve_ablation_ancillas(candidate))
    base = replace(base, pool=[t for t in base.pool if set(t.ancillas) <= allocation], added=[])
    delta = 3+3j
    moved = [SeamCheck(r['basis'], frozenset(complex(*q)+delta for q in r['data']),
                       tuple(complex(*q)+delta for q in r['ancillas'])) for r in recipe['selected']]
    dual = [replace(t, basis={'X':'Z', 'Z':'X'}[t.basis]) for t in moved]
    variants = {}
    for name, checks in [('literal_translation', moved), ('translated_seam_xz_swapped', dual)]:
        conflicts = []
        for i, check in enumerate(checks):
            for fixed in base.fixed.tiles:
                overlap = check.data & fixed.data_set
                if check.basis != fixed.basis and len(overlap) % 2:
                    conflicts.append(dict(seam_index=i, seam_basis=check.basis,
                        seam_data_xy=xy(check.data), fixed_basis=fixed.basis,
                        fixed_data_xy=xy(fixed.data_set), fixed_measure_xy=xy([fixed.measure_qubit])[0],
                        fixed_kind='surface' if fixed.flags & {'cycle=shingle', 'cycle=shingle-boundary'} else 'local_graft',
                        overlap_xy=xy(overlap)))
        variants[name] = dict(conflicts=conflicts,
            counts={kind: sum(r['fixed_kind']==kind for r in conflicts) for kind in ('surface', 'local_graft')},
            missing_data_xy=xy(set().union(*(t.data for t in checks))-set(base.data)),
            ancillas_outside_allocation_xy=xy(set().union(*(set(t.ancillas) for t in checks))-allocation))
    stabilizers = {(t.basis, t.data_set) for t in base.initial.tiles if t.data_set}
    flipped = {({'X':'Z', 'Z':'X'}[b], support) for b, support in stabilizers}
    assert stabilizers == flipped
    assert len(variants['literal_translation']['conflicts']) == len(prior['literal_translated_seam']['anticommuting_pairs']) == 3
    original_conflicts = {(r['translated_seam_index'], r['fixed_basis'], tuple(map(tuple, r['fixed_data_xy'])))
                          for r in prior['literal_translated_seam']['anticommuting_pairs']}
    remaining_original = [r for r in variants['translated_seam_xz_swapped']['conflicts']
        if (r['seam_index'], r['fixed_basis'], tuple(map(tuple, r['fixed_data_xy']))) in original_conflicts]
    assert not remaining_original
    result = dict(scope='Static diagnostic: only the 21 translated seam check bases are swapped. IC, fixed local graft, final surface target, and hardware remain unchanged. No circuit is adopted.',
        initial_d3_stabilizer_supports_xz_self_dual=True,
        initial_nonempty_checks=len(stabilizers),
        variants=variants,
        original_three_conflicts_remaining_after_swap=len(remaining_original),
        does_not_establish_general_impossibility=True,
        does_not_certify_signed_logical_channel_or_fault_tolerance=True,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
