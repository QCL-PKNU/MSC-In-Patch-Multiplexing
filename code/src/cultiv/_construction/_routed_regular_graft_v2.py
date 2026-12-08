"""Local parity circuits permitting a data qubit as an uncomputed bridge.

Gidney's pentagon circuits already use data-data CNOTs. A check pool restricted
to data adjacent to one/two ancillas excludes these geometries. Here a remote
CNOT at Manhattan distance two is exactly four nearest-neighbor CNOTs; its
bridge is restored, never reset. Fault tolerance is NOT assumed from this
identity: the complete circuit must pass the existing fault audit.
"""
from dataclasses import replace, dataclass
from collections import deque
from itertools import combinations

import gen
from ._anchored_graft import SeamCheck
from ._direct_graft import make_direct_graft_round
from ._regular_graft_geometry import adaptive_base as geometric_base


@dataclass(frozen=True)
class PathCheck(SeamCheck):
    paths: tuple = ()


def path_between(a,b,allocation,limit=4):
    queue=deque([(a,)])
    seen={a}
    while queue:
        path=queue.popleft()
        if path[-1]==b:return path
        if len(path)>limit:continue
        for delta in (1,-1,1j,-1j):
            q=path[-1]+delta
            if q in allocation and q not in seen:
                seen.add(q);queue.append((*path,q))
    return None


def bridge_for(a,q,data):
    return next((b for b in sorted(data,key=lambda p:(p.real,p.imag)) if abs(a-b)==1 and abs(b-q)==1),None)


def add_routed_pool(base,allocation):
    data=set(base.data)
    fixed=list(base.all_checks)
    logicals={b:set(base.fixed.get_observable_by_basis(0,b).keys()) for b in 'XZ'}
    # Only the opened seam needs new checks; all distant stabilizers retain
    # their original physical schedule.
    from ._escape_stage import make_hybrid_color_surface_code
    from ._regular_layout_graft import SURFACE_FLAGS
    ref=make_hybrid_color_surface_code(dcolor=base.dcolor,dsurface=base.dsurface,obs_location='right')
    local=gen.Patch([t.with_transformed_coords(base.frame) for t in ref.tiles if not t.flags&SURFACE_FLAGS])
    near_local={q+delta for q in local.used_set for delta in (0,1,-1,1j,-1j,2,-2,2j,-2j)}
    anchors={t.measure_qubit for t in base.dropped_surface}|near_local
    anchors&=allocation-data
    pool={(t.basis,t.data):t for t in base.pool}
    # Ancillas introduced by the local color-code insert can occupy positions
    # that were DATA in the original surface code. They cannot be recovered
    # from dropped surface measurement centers alone.
    order=lambda p:(p.real,p.imag)
    def consider(support,aa):
        for basis in 'XZ':
            other='Z' if basis=='X' else 'X'
            if (basis,support) in pool:continue
            if len(support&logicals[other])%2:continue
            if any(bb==other and len(support&ss)%2 for bb,ss in fixed):continue
            pool[basis,support]=SeamCheck(basis,support,aa)
    for a in sorted(anchors,key=order):
        links=[(a,)]+[(a,b) for b in anchors if order(a)<order(b) and abs(a-b)==1]
        for aa in links:
            points=sorted({q for q in data if any(abs(q-m)==1 for m in aa)},key=order)
            for n in range(2,min(6,len(points))+1):
                for qs in combinations(points,n):consider(frozenset(qs),aa)
    for a in sorted(anchors,key=lambda p:(p.real,p.imag)):
        near={q for q in data if abs(q-a)==1}
        for bridge in sorted(near,key=lambda p:(p.real,p.imag)):
            extra={q for q in data if abs(q-bridge)==1 and q!=a}
            points=sorted(near|extra,key=lambda p:(p.real,p.imag))
            for n in range(2,min(6,len(points))+1):
                for qs in combinations(points,n):
                    support=frozenset(qs)
                    for b in 'XZ':
                        other='Z' if b=='X' else 'X'
                        if (b,support) in pool:continue
                        if len(support&logicals[other])%2:continue
                        if any(bb==other and len(support&ss)%2 for bb,ss in fixed):continue
                        pool[b,support]=SeamCheck(b,support,(a,))
    # Include every hardware-compatible original local Gidney parity as an
    # optional generator. Exact local CNOT routing makes these checks physical
    # even when a single-ancilla/two-adjacent-ancilla star cannot express them.
    for t in local.tiles:
        if not t.data_set or not t.data_set<=data or t.measure_qubit in data or t.measure_qubit not in allocation:continue
        key=(t.basis,t.data_set)
        if key in pool:continue
        other='Z' if t.basis=='X' else 'X'
        if len(t.data_set&logicals[other])%2:continue
        if any(bb==other and len(t.data_set&ss)%2 for bb,ss in fixed):continue
        paths=tuple(path_between(t.measure_qubit,q,allocation) for q in sorted(t.data_set,key=order))
        if any(p is None for p in paths):continue
        pool[key]=PathCheck(t.basis,t.data_set,(t.measure_qubit,),paths)
    return replace(base,pool=list(pool.values()))


def adaptive_base(d,D,origin,allocation,**kwargs):
    return add_routed_pool(geometric_base(d,D,origin,allocation,**kwargs),allocation)


def make_routed_round(candidate):
    if any(isinstance(t,PathCheck) for t in candidate.added):
        return make_path_round(candidate)
    short=[];routed=[]
    for t in candidate.added:
        if all(any(abs(q-a)==1 for a in t.ancillas) for q in t.data):short.append(t)
        else:routed.append(t)
    base=make_direct_graft_round(replace(candidate,added=short))
    if not routed:return base
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    qubits=set(base.q2i)|set(candidate.data)|{a for t in routed for a in t.ancillas}
    builder=gen.Builder.for_qubits(qubits)
    remap={i:builder.q2i[q] for q,i in base.q2i.items()}
    builder.circuit+=_as_circuit(_to_physical_frame(base.circuit,remap,0,0))
    builder.append('TICK')
    for t in routed:
        assert len(t.ancillas)==1
        a=t.ancillas[0]
        assert a not in candidate.data
        builder.append('RX' if t.basis=='X' else 'RZ',[a]);builder.append('TICK')
        for q in sorted(t.data,key=lambda p:(p.real,p.imag)):
            if abs(a-q)==1:pairs=[(a,q)]
            else:
                b=bridge_for(a,q,candidate.data)
                if b is None:raise ValueError('no allocated nearest-neighbor bridge')
                pairs=[(a,b),(b,q),(a,b),(b,q)]
            for x,y in pairs:
                builder.append('CX',[(x,y) if t.basis=='X' else (y,x)])
                builder.append('TICK')
        builder.append('MX' if t.basis=='X' else 'MZ',[a],measure_key_func=None)
        builder.append('TICK')
    flows=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),
                      gen.Flow(end=p,measurement_indices='auto',center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    result=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows)
    result.verify()
    return result


def make_path_round(candidate):
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    routed=[t for t in candidate.added if isinstance(t,PathCheck)]
    raw=make_routed_round(replace(candidate,added=[t for t in candidate.added if not isinstance(t,PathCheck)]))
    qubits=set(raw.q2i)|{q for t in routed for path in t.paths for q in path}
    builder=gen.Builder.for_qubits(qubits)
    mapping={i:builder.q2i[q] for q,i in raw.q2i.items()}
    builder.circuit+=_as_circuit(_to_physical_frame(raw.circuit,mapping,0,0));builder.append('TICK')
    for t in routed:
        a=t.ancillas[0]
        builder.append('RX' if t.basis=='X' else 'R',[a]);builder.append('TICK')
        for path in t.paths:
            n=len(path)-1
            indices=[0] if n==1 else [*range(n),*range(n-2,-1,-1),*range(1,n),*range(n-2,0,-1)]
            for i in indices:
                x,y=path[i:i+2]
                builder.append('CX',[(x,y) if t.basis=='X' else (y,x)]);builder.append('TICK')
        builder.append('MX' if t.basis=='X' else 'M',[a],measure_key_func=None);builder.append('TICK')
    flows=[]
    for b,qs in candidate.all_checks:
        p=gen.PauliMap({q:b for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),gen.Flow(end=p,measurement_indices='auto',center=0)])
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='X')
    flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis='Z')
    result=gen.Chunk(circuit=builder.circuit,q2i=builder.q2i,flows=flows);result.verify()
    return result
