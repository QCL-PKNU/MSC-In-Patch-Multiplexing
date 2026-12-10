"""Compare the same anchored direct-graft family at frozen sites 15 and 11."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from cultiv._construction._anchored_graft import SeamCheck, make_anchored_graft_candidate
from cultiv._construction._direct_graft import reserve_ablation_ancillas, protect_reference_bulk
from cultiv._construction._positioned_escape import SiteFrame
from cultiv._construction._surface_code import make_surface_code

import ic_corner_inclusive_20261126 as study

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'code/docs/ic_d3_d15_edge_11_vs_15_20261209'


def xy(points):
    return [[q.real, q.imag] for q in sorted(points, key=lambda q: (q.real, q.imag))]


def test_same_family_position_comparison():
    from ic_site_atlas_scip_20261126 import scip_milp
    import cultiv._construction._direct_graft as direct

    sources = [Path(__file__), ROOT / 'code/src/cultiv/_construction/_direct_graft.py',
               ROOT / 'code/src/cultiv/_construction/_anchored_graft.py',
               ROOT / 'code/src/cultiv/_construction/_surface_code.py']
    def read(relative):
        path = ROOT / relative
        sources.append(path)
        return json.loads(path.read_text())
    contract = read('code/docs/ic_inplace_direct_escape_20261208/contract.json')
    layout = contract['layouts']['d3_D15']
    sites = {number: next(s for s in layout['sites'] if s['index'] == index)
             for number, index in ((15, 28), (11, 75))}
    delta = complex(*sites[11]['origin_xy']) - complex(*sites[15]['origin_xy'])
    assert delta == 3+3j
    assert {complex(*q)+delta for q in sites[15]['support_xy']} == {
        complex(*q) for q in sites[11]['support_xy']}
    A = {complex(*q) for q in layout['allocation']}
    bases = {}
    rows = []
    for number in (15, 11):
        origin = complex(*sites[number]['origin_xy'])
        raw = make_anchored_graft_candidate(dcolor=3, dsurface=15, frame=SiteFrame(origin),
                                            local_policy='reference', seam_extent='to_boundaries')
        reserved = reserve_ablation_ancillas(raw)
        protected = protect_reference_bulk(reserved)
        base = replace(protected, pool=[t for t in protected.pool if set(t.ancillas) <= A], added=[])
        assert base.initial.used_set <= A
        bases[number] = base
        rows.append(dict(site=number, origin_xy=sites[number]['origin_xy'],
                         origin_uv=[(origin.real-origin.imag)/2, (origin.real+origin.imag)/2],
                         data=len(base.data), fixed_checks=len(base.fixed.tiles), pool=len(base.pool),
                         additional_matching_reference_bulk_checks=len(protected.fixed.tiles)-len(reserved.fixed.tiles)))
    standard = make_surface_code(15, 15)
    target = standard.stabilizers.m2tile
    correspondences = []
    for tile in standard.tiles:
        moved = tile.with_transformed_coords(lambda q: q+delta)
        other = target.get(moved.measure_qubit)
        if other is not None and other.data_set == moved.data_set:
            correspondences.append(dict(source_measure_xy=xy([tile.measure_qubit])[0],
                                        shifted_measure_xy=xy([other.measure_qubit])[0],
                                        source_basis=tile.basis, shifted_target_basis=other.basis))
    assert correspondences and all(r['source_basis'] != r['shifted_target_basis'] for r in correspondences)
    saved = read('code/docs/ic_regular_escape_combined_20261207/d3_D15/jobs/0028.json')
    recipe = saved['construction']['first_recipe']
    checks = [SeamCheck(r['basis'], frozenset(complex(*q) for q in r['data']),
                       tuple(complex(*q) for q in r['ancillas'])) for r in recipe['selected']]
    control = replace(bases[15], added=checks)
    control_diagnosis = control.diagnose()
    assert control_diagnosis['encoded_qubits'] == 1 and control_diagnosis['anticommuting_pairs'] == 0
    moved_checks = [SeamCheck(t.basis, frozenset(q+delta for q in t.data),
                             tuple(q+delta for q in t.ancillas)) for t in checks]
    conflicts = []
    for i, t in enumerate(moved_checks):
        for fixed in bases[11].fixed.tiles:
            overlap = t.data & fixed.data_set
            if t.basis != fixed.basis and len(overlap) % 2:
                conflicts.append(dict(translated_seam_index=i, seam_basis=t.basis,
                                      seam_data_xy=xy(t.data), fixed_basis=fixed.basis,
                                      fixed_data_xy=xy(fixed.data_set), overlap_xy=xy(overlap)))
    moved_data_missing = set().union(*(t.data for t in moved_checks)) - set(bases[11].data)
    # Re-run the unchanged first-stage constraints used by the successful family.
    old_solver = direct.milp
    try:
        direct.milp = scip_milp
        candidate, initialization, search = direct.solve_syndrome_preserving_graft(
            bases[11], time_limit=45, require_final_degree_two=True, require_single_logical=False)
    finally:
        direct.milp = old_solver
    older = read('code/docs/ic_corner_inclusive_20261126/d3_D15/jobs/0075.json')
    rejected = read('code/docs/ic_direct_escape_existing_structure_20261208/syndrome_root/d3_D15_j0075/audit.json')
    reverse = read('code/docs/ic_direct_escape_existing_structure_20261208/reverse_bridges_syndrome_root/d3_D15_j0075/audit.json')
    indirect = read('code/docs/ic_regular_escape_allocated_20261207/d3_D15/jobs/0075.json')
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(scope='Same-family structural comparison and existing fault evidence; no new circuit adopted.',
                  IC_shape_is_exact_translation=True, delta_xy=xy([delta])[0], delta_uv=[0, 3],
                  target_boundary_fixed=True, same_global_checkerboard_phase=False,
                  surface_check_correspondences=correspondences, candidates=rows,
                  site15_saved_control=control_diagnosis,
                  literal_translated_seam=dict(checks=len(checks), data_missing_xy=xy(moved_data_missing),
                                              anticommuting_pairs=conflicts),
                  site11_same_family_recheck=search,
                  site11_prior_same_family=older['construction']['first_search'],
                  saved_physical_faults=dict(site15=saved['audit']['single_faults'],
                                            site11_syndrome_root=rejected['audit']['single_faults'],
                                            site11_reverse_bridge=reverse['audit']['single_faults']),
                  site11_indirect_route=dict(passed=indirect['passed'], protocol=indirect['protocol'],
                                             geometry=indirect['geometry']),
                  no_general_impossibility_claim=True,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT / 'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    assert candidate is None and search['solver_status'] == 2, search
