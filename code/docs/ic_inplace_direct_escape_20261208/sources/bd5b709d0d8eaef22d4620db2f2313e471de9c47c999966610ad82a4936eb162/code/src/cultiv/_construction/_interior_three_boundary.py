"""Experimental three-interface grafts; no acceptance is inferred from search.

The original red-Z and blue-X expansions are retained. A green boundary
check is extended across the previously free third side using the same
six-body color-check geometry. All three interfaces are solved jointly.
"""
from dataclasses import replace
from itertools import combinations

import gen

from ._anchored_graft import SeamCheck, make_anchored_graft_candidate
from ._direct_graft import protect_reference_bulk
from ._positioned_escape import SiteFrame


def ablate_three_boundary(candidate):
    """Apply Gidney's keep/drop/split rules to the actual modified local tiles.

    An extended green hexagon is no longer a four-body boundary green.
    The lower-green rule retains a two-body Z check. Completion below adds
    the complementary four-body Z check, so the original six-body parity
    survives as their product. The old split helper has become data and
    must not be reset as an ancilla.
    """
    local=[t for t in candidate.fixed.tiles
           if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}]
    extended_green_x={t.measure_qubit+1 for t in local
                      if t.basis=='X' and 'color=g' in t.flags and len(t.data_set)==6}
    greens={t.measure_qubit for t in local if t.basis=='Z' and 'color=g' in t.flags
            and len(t.data_set)==4 and t.measure_qubit not in extended_green_x}
    near_blues={t.measure_qubit for t in local if t.basis=='Z' and 'color=b' in t.flags
                and t.measure_qubit-2+1j in greens}
    bottom_blues={t.measure_qubit for t in local if t.basis=='Z' and 'color=b' in t.flags and len(t.data_set)==4}
    near_bottom_greens={t.measure_qubit for t in local if t.basis=='Z' and 'color=g' in t.flags
                        and t.measure_qubit-1j+2 in bottom_blues}
    near_greens={t.measure_qubit for t in local if t.basis=='Z' and 'color=g' in t.flags
                 and len(t.data_set)==6 and t.measure_qubit+2j in near_blues
                 and t.measure_qubit not in near_bottom_greens}
    tiles=[]
    for t in candidate.fixed.tiles:
        m=t.measure_qubit
        if t.flags & {'cycle=shingle','cycle=shingle-boundary'}:
            tiles.append(t);continue
        if m in near_greens:
            tiles.append(t.with_edits(data_qubits=[m+1j,m-1+1j],flags=t.flags ^ {'lost-to-transition'}))
        elif m in greens:
            flags=t.flags ^ {'cycle=superdense-boundary-edge','cycle=superdense'}
            tiles.append(t.with_edits(measure_qubit=m-1+1j,data_qubits=[m+1j,m-1-1j],flags=flags))
            tiles.append(t.with_edits(data_qubits=[m+1,m-1j]))
        elif m in near_blues or m in bottom_blues:
            dropped={m-2,m-1+1j}
            if m-2j in near_greens:dropped|={m-1j,m-1-1j}
            tiles.append(t.with_edits(data_qubits=set(t.data_qubits)^dropped))
        elif m in near_bottom_greens:
            flags={'lost-to-transition'}
            by_m={a.measure_qubit:a for a in local}
            if m-4 in greens and len(by_m[m-3j-2].data_set)!=5:flags.clear()
            tiles.append(t.with_edits(data_qubits=[m+1,m-1j],flags=t.flags ^ flags))
        elif 'color=r' in t.flags:
            if t.basis=='X':t=t.with_edits(data_qubits=[None])
            tiles.append(t.with_edits(flags=t.flags ^ {'cycle=bell-flagged-Z','cycle=superdense'}))
        elif 'color=g' in t.flags and len(t.data_set)!=5:
            if t.basis=='Z':t=t.with_edits(data_qubits=[None])
            tiles.append(t.with_edits(flags=t.flags ^ {'cycle=bell-flagged-X','cycle=superdense'}))
        else:tiles.append(t)
    code=gen.StabilizerCode(stabilizers=[t.with_edits(flags=t.flags-{'color=r','color=g','color=b'})
                                       for t in tiles],logicals=candidate.fixed.logicals)
    code.verify()
    return replace(candidate,fixed=code)


def rebuild_pool(candidate):
    """Enumerate real one-/two-ancilla local checks; never relabel data as ancilla."""
    data=set(candidate.data)
    local=gen.Patch([t for t in candidate.fixed.tiles
                    if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}])
    neighbourhood={q+d for q in local.used_set for d in (0,1,-1,1j,-1j,2,-2,2j,-2j)}
    anc={q+d for q in data for d in (1,-1,1j,-1j)}-data
    anc &= neighbourhood | {t.measure_qubit for t in candidate.dropped_surface}
    order=lambda q:(q.real,q.imag)
    supports={}
    logicals={b:set(candidate.fixed.get_observable_by_basis(0,b).keys()) for b in 'XZ'}
    for a in sorted(anc,key=order):
        links=[(a,)]+[(a,b) for b in sorted(anc,key=order) if order(a)<order(b) and abs(a-b)==1]
        for aa in links:
            near=sorted({q for m in aa for q in (m+1,m-1,m+1j,m-1j) if q in data},key=order)
            for size in range(1,min(len(near),6)+1):
                for qs in combinations(near,size):
                    support=frozenset(qs)
                    for b in 'XZ':
                        other='Z' if b=='X' else 'X'
                        if len(support & logicals[other])%2:continue
                        if any(t.basis==other and len(t.data_set & support)%2 for t in candidate.fixed.tiles):continue
                        supports.setdefault((b,support),SeamCheck(b,support,aa))
    return replace(candidate,pool=list(supports.values()),added=[])


def make_three_boundary_base(*,dsurface=15,extended_basis='X',extent='to_boundaries'):
    if extended_basis not in ('X','Z','XZ'):raise ValueError(extended_basis)
    base=make_anchored_graft_candidate(dcolor=3,dsurface=dsurface,frame=SiteFrame(origin=8+0j),
                                      local_policy='reference',seam_extent=extent)
    local=[];surface=[];extra={base.frame(2j),base.frame(1+3j)}
    for t in base.fixed.tiles:
        if t.flags & {'cycle=shingle','cycle=shingle-boundary'}:surface.append(t);continue
        if 'color=g' in t.flags and len(t.data_set)==4 and t.basis in extended_basis:
            t=t.with_edits(data_qubits=t.data_set|extra)
        local.append(t)
    local_patch=gen.Patch(local)
    data=(set(base.data)|extra)-local_patch.measure_set
    kept=[];dropped=list(base.dropped_surface)
    for t in surface:
        if (not t.data_set<=data or t.measure_qubit in local_patch.used_set or
            any(t.basis!=a.basis and len(t.data_set&a.data_set)%2 for a in local)):
            dropped.append(t)
        else:kept.append(t)
    code=gen.StabilizerCode(stabilizers=[*local,*kept],logicals=base.fixed.logicals)
    code.verify()
    base=replace(base,fixed=code,data=tuple(sorted(data,key=lambda q:(q.real,q.imag))),
                 dropped_surface=tuple(dropped),added=[])
    final=ablate_three_boundary(base)
    final_local=gen.Patch([t for t in final.fixed.tiles
                          if not t.flags & {'cycle=shingle','cycle=shingle-boundary'}])
    if final_local.measure_set & local_patch.data_set:
        raise ValueError('ablation measurement ancilla would reset grown color data')
    removed=final_local.measure_set & set(base.data)
    if removed:
        dropped=[t for t in base.fixed.tiles if t.data_set & removed]
        base=replace(base,data=tuple(q for q in base.data if q not in removed),
            fixed=gen.StabilizerCode(stabilizers=[t for t in base.fixed.tiles if not t.data_set & removed],
                                    logicals=base.fixed.logicals),
            dropped_surface=base.dropped_surface+tuple(dropped))
    return protect_reference_bulk(rebuild_pool(base))


def complete_three_boundary_ablation(candidate):
    """Complete Gidney-style dropping with commuting physical local checks.

    These are actual new final measurements, never a change to the logical
    reference or a silent deletion of an extra encoded qubit.
    """
    from ._anchored_graft import _add
    final=ablate_three_boundary(candidate)
    qi={q:i for i,q in enumerate(final.data)};n=len(qi)
    def bits(b,qs):return sum(1<<qi[q] for q in qs)<<(n if b=='Z' else 0)
    pivots={}
    for b,qs in final.all_checks:_add(bits(b,qs),pivots)
    available=rebuild_pool(final).pool
    selected=list(final.added);checks=list(final.all_checks)
    for t in sorted(available,key=lambda t:(len(t.data),len(t.ancillas),t.basis,tuple(sorted((q.real,q.imag) for q in t.data)))):
        if len(t.data)<2:continue
        if any(bb!=t.basis and len(qs&t.data)%2 for bb,qs in checks):continue
        if any(sum(bb==t.basis and q in qs for bb,qs in checks)>=2 for q in t.data):continue
        if _add(bits(t.basis,t.data),pivots):
            selected.append(t);checks.append((t.basis,t.data))
    return replace(final,added=selected)


def solve_three_boundary_ablation(candidate, *, time_limit=60):
    """Ablate the newly colored seam too, then split using local two-body checks.

    The initial-channel constraints belong to growth. This stage constrains
    both existing output logicals instead; actual signed flows through its
    measurement circuit are still required by make_connected_candidate.
    """
    from ._anchored_matchable import assign_seam_colors
    from ._direct_graft import solve_syndrome_preserving_graft
    colors,_=assign_seam_colors(candidate)
    final=ablate_three_boundary(candidate)
    keep=[t for t in candidate.added
          if colors.get((t.basis,t.data))!=('r' if t.basis=='X' else 'g')]
    final=rebuild_pool(replace(final,added=[]))
    known={(t.basis,t.data):t for t in keep}
    pool={key:t for key,t in known.items()}
    for t in final.pool:
        if len(t.data)==2:pool.setdefault((t.basis,t.data),t)
    final=replace(final,pool=list(pool.values()))
    result,_,info=solve_syndrome_preserving_graft(final,time_limit=time_limit,max_degree=2,
        require_single_logical=True,enforce_input_channel=False,
        required_checks=[(t.basis,t.data) for t in keep])
    return result,info


def make_exterior_preparation(candidate, *, rounds=2):
    """Measure only new-region stabilizers before coupling to the IC.

    This changes the physical schedule and adds real qubit-round cost. It is
    not implied by the original corner protocol. No IC data qubit is used;
    measurement relations are retained by growth_boundary_flows at the join.
    """
    from ._direct_graft import make_direct_graft_round
    seed=candidate.initial.data_set
    fixed=[t for t in candidate.fixed.tiles
           if t.flags & {'cycle=shingle','cycle=shingle-boundary'} and not t.data_set&seed]
    added=[t for t in candidate.added if not t.data&seed]
    partial=replace(candidate,fixed=gen.StabilizerCode(stabilizers=fixed,logicals=[]),added=added)
    raw=make_direct_graft_round(partial,seam_first=True)
    used=set()
    for inst in raw.circuit.flattened():
        if inst.name in ('QUBIT_COORDS','SHIFT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','TICK'):continue
        used.update(t.value for t in inst.targets_copy() if t.is_qubit_target)
    if used & {raw.q2i[q] for q in seed}:raise ValueError('exterior preparation touches IC data')
    return gen.Chunk(circuit=raw.circuit*rounds,q2i=raw.q2i,flows=[])


def load_three_boundary_candidate(*,dsurface=15):
    """Load the finite d1=3 witness, extending only the ordinary far surface bulk.

    Public acceptance is separately checked at D=15/19/23. Returning a
    candidate does not certify another distance or arbitrary seed location.
    """
    import json
    from pathlib import Path
    from ._three_boundary_certificate import three_boundary_certificate
    if dsurface not in (15,19,23):
        raise ValueError('three-interface research family supports D=15,19,23 only')
    recipe=json.loads(Path(__file__).with_name('_three_boundary_recipe.json').read_text())
    base=make_three_boundary_base(dsurface=dsurface,extended_basis=recipe['extended_basis'])
    added=[SeamCheck(t['basis'],frozenset(complex(*q) for q in t['data']),
                     tuple(complex(*q) for q in t['ancillas'])) for t in recipe['selected']]
    if not set(added)<=set(base.pool):raise ValueError('frozen three-interface checks left the physical pool')
    candidate=replace(base,added=added)
    final=complete_three_boundary_ablation(candidate)
    for c in (candidate,final):
        diagnosis=c.diagnose()
        if diagnosis['encoded_qubits']!=1 or diagnosis['anticommuting_pairs']:
            raise ValueError('three-interface layout is not a commuting one-qubit code')
    certificate=three_boundary_certificate(candidate)
    if not certificate['three_interface_witness_passed']:
        raise ValueError('third interface is missing, disconnected, or a pure-state decoration')
    init={complex(*r['xy']):r['basis'] for r in recipe['initialization']}
    for q in set(candidate.data)-candidate.initial.data_set:
        init.setdefault(q,'Z' if (q-candidate.frame.origin).imag<0 else 'X')
    return candidate,final,init,certificate
