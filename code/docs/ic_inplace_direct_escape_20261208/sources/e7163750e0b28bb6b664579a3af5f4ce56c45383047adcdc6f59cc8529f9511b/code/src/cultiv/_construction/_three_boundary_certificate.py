"""Geometric and algebraic witnesses that the third interface is not decorative."""
from ._anchored_graft import _rank,_add,_reduce


def three_boundary_certificate(candidate):
    o=candidate.frame.origin
    sides={
        'top':({o,o+3,o+4},lambda q:(q-o).imag<0),
        'right':({o+4,o+3+2j,o+2+3j},lambda q:3*(q-o).real+2*(q-o).imag>15),
        'left':({o,o+1+1j,o+2+3j},lambda q:3*(q-o).real-2*(q-o).imag < -1),
    }
    crossings={name:[] for name in sides}
    for b,qs in candidate.all_checks:
        for name,(boundary,outside) in sides.items():
            if qs&boundary and any(outside(q) for q in qs):
                crossings[name].append(dict(basis=b,data=[[q.real,q.imag] for q in sorted(qs,key=lambda q:(q.real,q.imag))]))
    extra={o+2j,o+1+3j}
    qi={q:i for i,q in enumerate(candidate.data)};n=len(qi)
    missing=extra-set(qi)
    if missing:
        return dict(crossing_checks=crossings,three_interface_witness_passed=False,
                    reason='third-interface data sites are still measurement helpers',
                    missing_data=[[q.real,q.imag] for q in sorted(missing,key=lambda q:(q.real,q.imag))])
    rows=[v<<(n if b=='Z' else 0) for b,v in candidate.masks()]
    on_extra=sum((1<<qi[q])|(1<<(qi[q]+n)) for q in extra)
    local_rank=_rank(rows)-_rank([v&~on_extra for v in rows])
    pivots={}
    for row in rows:_add(row,pivots)
    extension_parities={}
    for t in candidate.fixed.tiles:
        if 'color=g' not in t.flags or not extra<=t.data_set:continue
        parity=sum(1<<qi[q] for q in extra)<<(n if t.basis=='Z' else 0)
        extension_parities[t.basis]=dict(
            exterior_parity_is_stabilizer=_reduce(parity,pivots)==0,
            anticommuting_checks=[dict(basis=b,data=[[q.real,q.imag] for q in sorted(qs,key=lambda q:(q.real,q.imag))])
                                  for b,qs in candidate.all_checks if b!=t.basis and len(qs&extra)%2])
    # If rank == |extra|, these qubits form an independent pure stabilizer
    # state (e.g. a Bell pair); multiplying them into a color check is fake grafting.
    outside=sides['left'][1]
    links=[set(qs) for _,qs in candidate.all_checks if qs and all(outside(q) for q in qs)]
    reached=set(extra);parent={}
    changed=True
    while changed:
        changed=False
        for qs in links:
            old=qs&reached
            if old:
                p=min(old,key=lambda q:(q.real,q.imag))
                for q in qs-reached:parent[q]=p
                if qs-reached:reached|=qs;changed=True
    outer={q for q in reached if q in candidate.target.data_set and
           ((q.real-q.imag)/2==0 or (q.real+q.imag)/2==0)}
    path=[]
    if outer:
        q=min(outer,key=lambda q:(q.real,q.imag));path=[q]
        while q not in extra:q=parent[q];path.append(q)
        path.reverse()
    result=dict(crossing_checks=crossings,third_added_data=[[q.real,q.imag] for q in sorted(extra,key=lambda q:(q.real,q.imag))],
                third_added_data_local_stabilizer_rank=local_rank,
                third_added_data_is_pure_tensor_factor=local_rank==len(extra),
                extension_parities=extension_parities,
                third_exterior_path=[[q.real,q.imag] for q in path],
                third_exterior_reached_data=len(reached))
    result['three_interface_witness_passed']=(all(crossings.values()) and local_rank<len(extra) and bool(path)
        and any(not v['exterior_parity_is_stabilizer'] for v in extension_parities.values()))
    return result
