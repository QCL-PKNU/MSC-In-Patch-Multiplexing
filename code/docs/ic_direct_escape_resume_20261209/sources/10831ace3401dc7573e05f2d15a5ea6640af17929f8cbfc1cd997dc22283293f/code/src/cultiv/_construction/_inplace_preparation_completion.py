"""Extend existing exterior repetition protection to specified fault roots.

Research candidates only. No IC data are changed or moved. Protecting roots
is a static construction; gate-level and all-winner audits remain mandatory.
"""
from collections import deque
from dataclasses import replace

from ._inplace_encoded_site import subdivide_exterior_edge, _tile_identity, code_rank
from ._inplace_preparation_repetition import candidate, unsafe_preparations
from ._inplace_preparation_patterns import compatible_preparation, initial_syndromes_recoverable


def exterior_accessible(allocation, protected):
    allowed = set(allocation)-set(protected)
    if not allowed:
        return set()
    reached = set()
    queue = deque([min(allowed, key=lambda q:(q.real,q.imag))])
    while queue:
        q = queue.popleft()
        if q in reached:
            continue
        reached.add(q)
        queue.extend(q+d for d in (1,-1,1j,-1j) if q+d in allowed and q+d not in reached)
    return reached


def protect_preparation_roots(graft, initialization, allocation, *, roots, distance, D):
    g = replace(graft, padding=list(graft.padding), preparation_blocks=tuple(graft.preparation_blocks))
    init = dict(initialization)
    selected = set(unsafe_preparations(g, init)) | set(roots)
    assert selected <= set(init)
    assert not selected & g.initial.data_set
    existing_blocks = list(g.preparation_blocks)
    ports = set().union(*(set(p) for ps in g.initial_ports.values() for p in ps))
    for root in sorted(selected, key=lambda q:(q.real,q.imag)):
        if any(root in block for block in existing_blocks):
            continue
        prep = init[root]
        error_basis = 'Z' if prep == 'X' else 'X'
        block = [root]
        for _ in range(distance-1):
            free = set(allocation)-g.grown.data_set-g.reserved_ancillas-set(g.measurement_pair)
            protected = set(g.initial.data_set) | selected | set(block) | set().union(*existing_blocks)
            choices = []
            for parent in reversed(block):
                ids = [[_tile_identity(t) for t in code.tiles if t.basis == prep and parent in t.data_set]
                       for code in (g.grown, g.final)]
                if not all(ids) or any(None in v for v in ids):
                    continue
                for extra in free:
                    u, v = (extra.real-extra.imag)/2, (extra.real+extra.imag)/2
                    if not (0 <= u <= D-1 and 0 <= v <= D-1) or abs(extra-root) > 6:
                        continue
                    next_protected = protected | {extra}
                    accessible = exterior_accessible(allocation, next_protected)
                    if not (set(g.grown.data_set)-next_protected) <= accessible:
                        continue
                    endpoints = (next_protected-set(g.initial.data_set)) | ports
                    if any(not any(q+d in accessible for d in (1,-1,1j,-1j)) for q in endpoints):
                        continue
                    choices.append((abs(extra-root), abs(extra-parent), extra.real, extra.imag,
                                    parent.real, parent.imag, parent, extra, ids))
            if not choices:
                raise ValueError(f'no accessible in-domain repetition site for {root}, length {len(block)}')
            *_, parent, extra, ids = min(choices, key=lambda c:c[:6])
            index = 20000+len(g.padding)
            grown = subdivide_exterior_edge(g.grown, parent, extra, error_basis, index, extra, ids[0][0])
            final = subdivide_exterior_edge(g.final, parent, extra, error_basis, index, extra, ids[1][0])
            assert grown.logicals == final.logicals
            g = replace(g, grown=grown, final=final, padding=g.padding+[dict(
                kind='prepared_repetition', parent_xy=[parent.real,parent.imag],
                extra_xy=[extra.real,extra.imag], lengthened_error_basis=error_basis,
                preparation_basis=prep, root_xy=[root.real,root.imag])])
            init[extra] = prep
            block.append(extra)
        existing_blocks.append(frozenset(block))
    g = replace(g, preparation_blocks=tuple(existing_blocks))
    assert compatible_preparation(candidate(g), init)
    assert not initial_syndromes_recoverable(candidate(g), init)
    assert not unsafe_preparations(g, init)
    assert code_rank(g.grown)['k'] == code_rank(graft.grown)['k']
    assert code_rank(g.final)['k'] == code_rank(graft.final)['k']
    assert g.grown.data_set <= allocation
    return g, init, dict(protected_roots=[[q.real,q.imag] for q in sorted(selected,key=lambda q:(q.real,q.imag))],
                        added_data=len(init)-len(initialization), repetition_distance=distance,
                        all_resource_endpoints_exterior_accessible=True)


def cat_candidate_without_flag_prerouting(graft, code, allocation, *, d, D):
    """Select fixed/generic checks without requiring an unused flag layout.

    The verified-cat constructor supplies its OWN data/preparation/verification
    paths. A flagged-parity path that is never executed is not a prerequisite.
    """
    import gen
    from ._anchored_graft import AnchoredGraftCandidate, SeamCheck
    data = set(code.data_set)
    free = set(allocation)-data
    color = [t for t in code.tiles if _tile_identity(t) is None]
    patch = gen.Patch(color)
    original = patch.used_set <= allocation and not patch.measure_set & data
    fixed = list(color) if original else []
    generic = [] if original else [t for t in color if t.data_set]
    for t in code.tiles:
        if _tile_identity(t) is None:
            continue
        if 'inplace_modified' not in t.flags and t.measure_qubit in free and t.measure_qubit not in patch.used_set:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                    'cycle=shingle' if len(t.data_set) == 4 else 'cycle=shingle-boundary'}))
        elif t.data_set:
            generic.append(t)
    return AnchoredGraftCandidate(graft.target, graft.initial,
                gen.StabilizerCode(stabilizers=fixed, logicals=code.logicals),
                tuple(sorted(data,key=lambda q:(q.real,q.imag))),
                [SeamCheck(t.basis, t.data_set, ()) for t in generic], [], graft.frame, (), d, D)
