"""Local parity circuits permitting a data qubit as an uncomputed bridge.

Gidney's pentagon circuits already use data-data CNOTs. A check pool restricted
to data adjacent to one/two ancillas excludes these geometries. Here a remote
CNOT at Manhattan distance two is exactly four nearest-neighbor CNOTs; its
bridge is restored, never reset. Fault tolerance is NOT assumed from this
identity: the complete circuit must pass the existing fault audit.
"""
from dataclasses import replace
from itertools import combinations

import gen
from ._anchored_graft import SeamCheck
from ._direct_graft import make_direct_graft_round
from ._regular_graft_geometry import adaptive_base as geometric_base


def bridge_for(a,q,data):
    return next((b for b in sorted(data,key=lambda p:(p.real,p.imag)) if abs(a-b)==1 and abs(b-q)==1),None)


def add_routed_pool(base,allocation):
    data=set(base.data)
    fixed=list(base.all_checks)
    logicals={b:set(base.fixed.get_observable_by_basis(0,b).keys()) for b in 'XZ'}
    # Only the opened seam needs new checks; all distant stabilizers retain
    # their original physical schedule.
    anchors={t.measure_qubit for t in base.dropped_surface}|base.initial.measure_set
    anchors&=allocation-data
    pool={(t.basis,t.data):t for t in base.pool}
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
    return replace(base,pool=list(pool.values()))


def adaptive_base(d,D,origin,allocation,**kwargs):
    return add_routed_pool(geometric_base(d,D,origin,allocation,**kwargs),allocation)


def make_routed_round(candidate):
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
