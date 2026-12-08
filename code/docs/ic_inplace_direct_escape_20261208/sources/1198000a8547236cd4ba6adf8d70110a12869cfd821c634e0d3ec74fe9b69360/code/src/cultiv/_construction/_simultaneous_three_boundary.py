"""Separate experiments opening all three interfaces in the first graft round.

No two-interface stabilization or exterior-preparation rounds are inserted.
The frozen three-interface stabilizers, product initialization, Gidney-derived
superdense/shingle cycles, and keep/drop/split ablation are retained. Local
added-check ordering and optional exterior Bell preparation are varied. The default staged
factory does not import this module. Returning a circuit is not acceptance.
"""
from functools import lru_cache

import gen
import stim

from ._anchored_graft import make_connected_candidate
from ._anchored_matchable import assign_seam_colors
from ._escape_stage import make_hybrid_code_round_chunk
from ._integration import flow_to_extra_coords
from ._interior_three_boundary import load_three_boundary_candidate
from cultiv._decoding._shared_qubit_sampler import _to_physical_frame, _as_circuit


@lru_cache(None)
def candidates(dsurface=15):
    return load_three_boundary_candidate(dsurface=dsurface)


def make_simultaneous_round(candidate, *, seam_first=True,
                            x_order=(-1j, -1, 1, 1j),
                            z_order=(-1j, 1, -1, 1j),
                            order_overrides=None, seam_sort='original',
                            fixed_position=None):
    """Use real nearby CNOTs; a round measures the complete three-side code.

    Based on make_direct_graft_round, with explicit local ordering choices.
    No detector, postselection or observable labels are changed by a choice.
    """
    for order in (x_order, z_order):
        if len(order) != 4 or set(order) != {1, -1, 1j, -1j}:
            raise ValueError('orders must permute the four nearest directions')
    fixed = make_hybrid_code_round_chunk(code=candidate.fixed, obs_basis='Y')
    fixed.verify()
    qubits = set(candidate.data) | candidate.fixed.used_set
    for t in candidate.added:
        qubits.update(t.ancillas)
    builder = gen.Builder.for_qubits(qubits)
    remap = {i: builder.q2i[q] for q, i in fixed.q2i.items()}
    fixed_circuit = _as_circuit(_to_physical_frame(fixed.circuit, remap, 0, 0))

    def append_fixed():
        builder.circuit += fixed_circuit
        for f in fixed.flows:
            if not f.start and not f.end and f.obs_key is None:
                builder.circuit.append('DETECTOR',
                    [stim.target_rec(k-fixed.circuit.num_measurements)
                     for k in f.measurement_indices],
                    [f.center.real, f.center.imag, 0, *flow_to_extra_coords(f)])

    if fixed_position == 0 or (fixed_position is None and not seam_first):
        append_fixed()
    builder.tracker.next_measurement_index = builder.circuit.num_measurements
    builder.append('TICK')
    batches, used = [], []
    checks = list(candidate.added)
    if seam_sort == 'reverse':
        checks.reverse()
    elif seam_sort in ('x_first', 'z_first'):
        checks.sort(key=lambda t: t.basis != ('X' if seam_sort == 'x_first' else 'Z'))
    elif seam_sort != 'original':
        raise ValueError('unknown seam order')
    for t in checks:
        support = set(t.data) | set(t.ancillas)
        k = next((k for k, u in enumerate(used) if not support & u), len(used))
        if k == len(used):
            batches.append([])
            used.append(set())
        batches[k].append(t)
        used[k].update(support)
    if fixed_position is not None and not 0 <= fixed_position <= len(batches):
        raise ValueError('fixed block position is outside seam batches')
    for bi, batch in enumerate(batches):
        if fixed_position == bi and bi:
            append_fixed()
            builder.append('TICK')
            builder.tracker.next_measurement_index = builder.circuit.num_measurements
        for t in batch:
            builder.append('RX' if t.basis == 'X' else 'RZ', [t.ancillas[0]])
            if len(t.ancillas) == 2:
                builder.append('RZ' if t.basis == 'X' else 'RX', [t.ancillas[1]])
        builder.append('TICK')
        for t in batch:
            if len(t.ancillas) == 2:
                a, b = t.ancillas
                builder.append('CX', [(a, b) if t.basis == 'X' else (b, a)])
        builder.append('TICK')
        ordered = []
        for t in batch:
            if len(t.ancillas) == 1:
                directions = (order_overrides or {}).get(
                    (t.basis, t.ancillas[0]), x_order if t.basis == 'X' else z_order)
                qs = [t.ancillas[0]+d for d in directions if t.ancillas[0]+d in t.data]
            else:
                qs = sorted(t.data, key=lambda q: (q.real, q.imag))
            if set(qs) != t.data or len(qs) != len(t.data):
                raise ValueError('seam contains a nonlocal or repeated data coupling')
            ordered.append(qs)
        for j in range(max(map(len, ordered))):
            for t, qs in zip(batch, ordered):
                if j < len(qs):
                    q = qs[j]
                    a = next(a for a in t.ancillas if abs(a-q) == 1)
                    builder.append('CX', [(a, q) if t.basis == 'X' else (q, a)])
            builder.append('TICK')
        for t in batch:
            if len(t.ancillas) == 2:
                a, b = t.ancillas
                builder.append('CX', [(a, b) if t.basis == 'X' else (b, a)])
        builder.append('TICK')
        for t in batch:
            if len(t.ancillas) == 2:
                b = t.ancillas[1]
                builder.append('MZ' if t.basis == 'X' else 'MX', [b], measure_key_func=None)
                builder.circuit.append('DETECTOR', [stim.target_rec(-1)],
                                       [b.real, b.imag, 0, -1, -9])
            builder.append('MX' if t.basis == 'X' else 'MZ',
                           [t.ancillas[0]], measure_key_func=None)
        builder.append('TICK')
    if fixed_position == len(batches) or (fixed_position is None and seam_first):
        append_fixed()
    flows = []
    for b, qs in candidate.all_checks:
        p = gen.PauliMap({q: b for q in qs})
        flows.extend([gen.Flow(start=p, measurement_indices='auto', center=0),
                      gen.Flow(end=p, measurement_indices='auto', center=0)])
    flows += candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows += candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    chunk = gen.Chunk(circuit=builder.circuit, q2i=builder.q2i, flows=flows)
    chunk.verify()
    return chunk


def make_simultaneous_three_boundary_escape(*, dsurface=15, rounds=3,
        final_rounds=2, seam_first=True, x_order=(-1j, -1, 1, 1j),
        z_order=(-1j, 1, -1, 1j), order_overrides=None,
        seam_sort='original', fixed_position=None, bell_bridge=None):
    """Experimental simultaneous graft, with unchanged IC and decoder contract."""
    candidate, final, init, _ = candidates(dsurface)
    colors, _ = assign_seam_colors(candidate)
    factory = lambda c: make_simultaneous_round(c, seam_first=seam_first,
        x_order=x_order, z_order=z_order, order_overrides=order_overrides,
        seam_sort=seam_sort, fixed_position=fixed_position)
    prefix = None
    if bell_bridge is not None:
        # Prepare only the two new third-interface data sites, before any
        # attachment. This is a resource-state variant, not a two-side graft.
        init = dict(init)
        init[candidate.frame.origin+2j] = 'X'
        init[candidate.frame.origin+1+3j] = 'Z'
        prefix = lambda c: make_third_boundary_bell_preparation(c, bridge=bell_bridge)
    connector = make_connected_candidate
    if prefix is not None:
        from ._simultaneous_resource_connection import make_resource_connected_candidate
        connector = make_resource_connected_candidate
    return connector(candidate, init, rounds=rounds,
        round_factory=factory, check_colors=colors, final_candidate=final,
        final_rounds=final_rounds, preserve_boundary_detectors=True,
        preserve_transition_products=True, growth_prefix=prefix)


def make_third_boundary_bell_preparation(candidate, *, bridge):
    """Three local CNOTs prepare a Bell pair, returning the bridge to |0>.

    The bridge's Z measurement flags its residual bit errors. There is no
    ideal Bell preparation and no reset/measurement of the cultivated data.
    """
    a, b = candidate.frame.origin+2j, candidate.frame.origin+1+3j
    if {a,b,bridge} & candidate.initial.data_set:
        raise ValueError('resource preparation would touch cultivated data')
    if bridge in candidate.data or abs(a-bridge)!=1 or abs(bridge-b)!=1:
        raise ValueError('bridge must be an unused nearby ancilla')
    builder=gen.Builder.for_qubits([a,b,bridge])
    builder.append('RZ',[bridge]);builder.append('TICK')
    for pair in ((a,bridge),(bridge,b),(a,bridge)):
        builder.append('CX',[pair]);builder.append('TICK')
    builder.append('MZ',[bridge],measure_key_func=None)
    builder.circuit.append('DETECTOR',[stim.target_rec(-1)],
                           [bridge.real,bridge.imag,0,-1,-9])
    builder.append('TICK')
    return gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=[])


@lru_cache(None)
def simultaneous_example(dsurface=15, quarter_turns=0):
    """Baseline simultaneous experiment in the shared-domain sampler format.

    NOT an accepted replacement: the baseline has a documented two-fault
    undetected logical witness. All three boundaries start in the first round.
    """
    from cultiv.direct_graft_escape import DirectGraftEscape
    from ._cultivation_stage import make_inject_and_cultivate_chunks_d3
    from ._positioned_escape import SiteFrame
    from ._surface_code import make_surface_code
    if quarter_turns not in range(4):
        raise ValueError('quarter_turns must be 0..3')
    c, final, _, cert = candidates(dsurface)
    circuit, parts = make_simultaneous_three_boundary_escape(dsurface=dsurface)
    center=dsurface-1; rotation=1j**quarter_turns
    transform=lambda q:None if q is None else center+rotation*(q-center)
    frame=SiteFrame(origin=transform(c.frame.origin),x_axis=rotation)
    return DirectGraftEscape(frame=frame,
        ic_chunks=[chunk.with_transformed_coords(frame)
                   for chunk in make_inject_and_cultivate_chunks_d3(style='unitary')],
        circuit=gen.stim_circuit_with_transformed_coords(circuit,transform),
        target=make_surface_code(dsurface,dsurface),
        final_checks=tuple((b,frozenset(transform(q) for q in qs)) for b,qs in final.all_checks),
        physical_parts={k:v.with_transformed_coords(transform) for k,v in parts.items()
                        if isinstance(v,gen.Chunk)},
        metadata=dict(kind='interior',variant='simultaneous-experiment',dcolor=3,
            target_size=dsurface,quarter_turns=quarter_turns,
            rounds_by_stage={'three_interface_graft':3,'matchable':2},
            interfaces_in_canonical_frame=cert,seed_moved=False,
            simultaneous_three_interface_attachment=True,
            fault_protection_gate_passed=False,known_two_fault_witness=True,
            claimed_circuit_distance=None,production_ready=False))
