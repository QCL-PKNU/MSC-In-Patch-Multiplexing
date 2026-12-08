"""Location-aware graft candidates for the frozen regular IC layouts.

The target boundary must follow the actual hardware reflection.  Its logical
representatives must avoid the color-code insert.  Neither operation moves
the IC.  These constructors are research candidates, requiring signed channel,
physical schedule, fault and branch audits before use.
"""
from dataclasses import replace

import gen
from ._anchored_graft import AnchoredGraftCandidate, SeamCheck
from ._color_code import make_color_code
from ._direct_graft import reserve_ablation_ancillas, protect_reference_bulk, ablate_reference_graft
from ._escape_stage import make_hybrid_color_surface_code
from ._interior_three_boundary import rebuild_pool
from ._positioned_escape import SiteFrame
from ._surface_code import make_surface_code


SURFACE_FLAGS = {'cycle=shingle', 'cycle=shingle-boundary'}


def target_for_hardware(D, reflected):
    target = make_surface_code(D, D)
    if reflected:
        center = D - 1
        target = target.with_transformed_coords(lambda q: center + (q-center).conjugate())
    return target


def logical_choices(target):
    """Four boundary representative pairs of the SAME target logical qubit."""
    # Derive parallel representatives from the target's actual X/Z direction,
    # including reflected rough/smooth boundaries.
    result = []
    for xside in (1, 0):
        for zside in (1, 0):
            pair = []
            for basis, side in [('X', xside), ('Z', zside)]:
                original = target.get_observable_by_basis(0, basis)
                keys = list(original.keys())
                uv = lambda q: ((q.real-q.imag)/2, (q.real+q.imag)/2)
                axis = next(k for k in (0, 1) if len({uv(q)[k] for q in keys}) == 1)
                values = [uv(q)[axis] for q in target.data_set]
                boundary = max(values) if side else min(values)
                pair.append(gen.PauliMap({q:basis for q in target.data_set if uv(q)[axis] == boundary}))
            result.append((xside, zside, tuple(pair)))
    return result


def _unflipped_base(d, D, origin, allocation, *, reflected=False, logical_sides=(1, 1),
                      third_interface=False):
    frame = SiteFrame(origin=origin)
    target = css_flip_code(target_for_hardware(D, reflected))
    logicals = next(pair for x,z,pair in logical_choices(target) if (x,z)==logical_sides)
    reference = make_hybrid_color_surface_code(dcolor=d, dsurface=D, obs_location='right')
    local = [t.with_transformed_coords(frame) for t in reference.tiles if not t.flags & SURFACE_FLAGS]
    if third_interface:
        if d != 3:
            raise ValueError('the explicit third-interface tile extension is d3 only')
        extra = {origin+2j, origin+1+3j}
        local = [t.with_edits(data_qubits=t.data_set | extra)
                 if t.basis=='Z' and 'color=g' in t.flags and len(t.data_set)==4 else t for t in local]
    initial = make_color_code(d, obs_location='all').with_transformed_coords(frame)
    lp = gen.Patch(local)
    data = (target.data_set-lp.measure_set) | lp.data_set
    if not lp.used_set <= allocation:
        raise ValueError('local graft requires unavailable qubits: '+str(sorted(lp.used_set-allocation,key=lambda q:(q.real,q.imag))))
    if not data <= allocation:
        raise ValueError('target data outside hardware')
    local_code = gen.StabilizerCode(stabilizers=local, logicals=[logicals])
    local_code.verify()
    uv = lambda q: ((q.real-q.imag)/2, (q.real+q.imag)/2)
    u0,u1 = min(uv(q)[0] for q in lp.used_set),max(uv(q)[0] for q in lp.used_set)
    v0,v1 = min(uv(q)[1] for q in lp.used_set),max(uv(q)[1] for q in lp.used_set)
    def corridor(q):
        u,v = uv(q)
        return (0<=u<=u1+1 and v0-1<=v<=v1+1) or (0<=v<=v1+1 and u0-1<=u<=u1+1)
    fixed = list(local)
    dropped = []
    for t in target.tiles:
        if (corridor(t.measure_qubit) or t.measure_qubit in lp.used_set or
            bool(t.data_set & lp.measure_set) or
            any(t.basis!=a.basis and len(t.data_set & a.data_set)%2 for a in local)):
            dropped.append(t)
        else:
            fixed.append(t.with_edits(flags={f'basis={t.basis}',
                'cycle=shingle' if len(t.data_set)==4 else 'cycle=shingle-boundary'}))
    code = gen.StabilizerCode(stabilizers=fixed, logicals=[logicals])
    code.verify()
    base = AnchoredGraftCandidate(target,initial,code,tuple(sorted(data,key=lambda q:(q.real,q.imag))),
                                 [],[],frame,tuple(dropped),d,D)
    if third_interface:
        from ._interior_three_boundary import ablate_three_boundary
        final = ablate_three_boundary(base)
        final_local = gen.Patch([t for t in final.fixed.tiles if not t.flags & SURFACE_FLAGS])
        if final_local.measure_set & lp.data_set:
            raise ValueError('ablation helper would reset graft data')
        removed = final_local.measure_set & set(base.data)
        lost = [t for t in base.fixed.tiles if t.data_set & removed]
        base = replace(base, data=tuple(q for q in base.data if q not in removed),
            fixed=gen.StabilizerCode(stabilizers=[t for t in base.fixed.tiles if not t.data_set & removed],
                                    logicals=base.fixed.logicals),
            dropped_surface=base.dropped_surface+tuple(lost))
    else:
        base = reserve_ablation_ancillas(base)
    base = protect_reference_bulk(rebuild_pool(base))
    final = ablate_three_boundary(base) if third_interface else ablate_reference_graft(base)
    required = set(base.data) | base.fixed.used_set | final.fixed.used_set
    if not required <= allocation:
        raise ValueError('complete graft/ablation requires unavailable qubits: '+str(sorted(required-allocation,key=lambda q:(q.real,q.imag))))
    return replace(base,pool=[t for t in base.pool if set(t.ancillas)<=allocation],added=[])


def css_flip_code(code):
    tiles=[]
    for t in code.tiles:
        flags={({'basis=X':'basis=Z','basis=Z':'basis=X'}.get(f,f)) for f in t.flags}
        tiles.append(t.with_xz_flipped().with_edits(flags=flags))
    return gen.StabilizerCode(stabilizers=tiles,
        logicals=[(z.with_xz_flipped(),x.with_xz_flipped()) for x,z in code.logicals])


def flip_candidate(c):
    def check(t):return SeamCheck('Z' if t.basis=='X' else 'X',t.data,t.ancillas)
    return replace(c,target=css_flip_code(c.target),fixed=css_flip_code(c.fixed),
                   added=[check(t) for t in c.added],pool=[check(t) for t in c.pool])


def make_regular_base(*args,**kwargs):
    return flip_candidate(_unflipped_base(*args,**kwargs))


def ablate_phase(c):
    return flip_candidate(ablate_reference_graft(flip_candidate(c)))


def ablate_third_phase(c):
    from ._interior_three_boundary import ablate_three_boundary
    return flip_candidate(ablate_three_boundary(flip_candidate(c)))


def complete_third_phase(c):
    from ._interior_three_boundary import complete_three_boundary_ablation
    return flip_candidate(complete_three_boundary_ablation(flip_candidate(c)))


def make_phase_round(candidate,*,seam_first=False):
    """Conjugate the actual reference schedule, including CNOT directions.

    No H gates are applied to the IC. The conjugated CSS measurement circuit
    is joined to the unchanged IC using newly solved signed logical flows.
    """
    import stim
    from ._direct_graft import make_direct_graft_round
    from ._integration import BASIS_COLOR_TO_EXTRA_COORDS
    raw=make_direct_graft_round(flip_candidate(candidate),seam_first=seam_first)
    reverse={tuple(v):k for k,v in BASIS_COLOR_TO_EXTRA_COORDS.items()}
    circuit=stim.Circuit()
    for inst in raw.circuit.flattened():
        name=inst.name;targets=inst.targets_copy();args=inst.gate_args_copy()
        if name=='CX':
            targets=[v for a,b in zip(targets[::2],targets[1::2]) for v in (b,a)]
        elif name in ('R','RZ','RX','M','MZ','MX'):
            name={'R':'RX','RZ':'RX','RX':'R','M':'MX','MZ':'MX','MX':'M'}[name]
        elif name=='DETECTOR':
            key=reverse.get(tuple(args[-2:]))
            if key is not None:
                args[-2:]=BASIS_COLOR_TO_EXTRA_COORDS[('Z' if key[0]=='X' else 'X')+key[1:]]
        elif name not in ('TICK','QUBIT_COORDS','SHIFT_COORDS'):
            raise ValueError('unexpected gate in CSS round: '+name)
        circuit.append(name,targets,args)
    flows=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),
                      gen.Flow(end=p,measurement_indices='auto',center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    result=gen.Chunk(circuit=circuit,q2i=raw.q2i,flows=flows)
    result.verify()
    return result
