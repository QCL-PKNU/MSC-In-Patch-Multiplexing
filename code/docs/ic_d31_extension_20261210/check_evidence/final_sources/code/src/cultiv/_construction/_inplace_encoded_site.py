"""In-place graft by replacing one surface-code data site with the IC code.

This is a NEW boundary construction, not an original Gidney corner circuit.
The exterior surface cellulation is contracted around the fixed IC footprint.
Its checks touching the replacement site use color-code logical operators.
No contraction measurement is executed: contraction is a classical code-design
operation on unused exterior qubits. Physical grafting initializes exterior
qubits and measures the complete full-D hybrid code. Ablation follows afterward.
"""
from dataclasses import dataclass,replace,field
import gen
from ._anchored_graft import AnchoredGraftCandidate,_rank
from ._color_code import make_color_code
from ._positioned_escape import SiteFrame
from ._surface_code import make_surface_code
from ._regular_layout_graft import logical_choices
from ._interior_three_boundary import ablate_three_boundary


def color_ablation(d,frame):
    initial=make_color_code(d,obs_location='all').with_transformed_coords(frame)
    c=AnchoredGraftCandidate(initial,initial,initial,tuple(sorted(initial.data_set,key=lambda q:(q.real,q.imag))),
                            [],[],frame,(),d,15)
    final=ablate_color_block(c).fixed
    final.verify()
    assert final.data_set<=initial.data_set
    return initial,final


def boundary_ports(code,*,max_total_degree=2):
    """Equivalent representatives with complementary boundary support.

    Multiplying all checks of a basis toggles exactly the data with odd
    same-basis degree. For a degree-two code, complementary representatives
    can each attach one exterior check without creating degree-three columns.
    The representatives are found in the specified target logical coset.
    """
    result={}
    for b in 'XZ':
        stabs=[set(t.data_set) for t in code.tiles if t.basis==b and t.data_set]
        all_product=set()
        for qs in stabs:all_product.symmetric_difference_update(qs)
        original=set(code.get_observable_by_basis(0,b).keys())
        best=None
        for mask in range(1<<len(stabs)):
            p=set(original)
            for j,qs in enumerate(stabs):
                if mask>>j&1:p.symmetric_difference_update(qs)
            other=p^all_product
            if any(sum(q in qs for qs in stabs)+int(q in p)+int(q in other)>max_total_degree for q in code.data_set):continue
            score=(max(len(p),len(other)),len(p)+len(other),tuple(sorted((q.real,q.imag) for q in p)))
            if best is None or score<best[0]:best=(score,(frozenset(p),frozenset(other)))
        if best is None:raise ValueError(f'no degree-{max_total_degree} complementary {b} ports')
        result[b]=best[1]
    return result


def initial_ports(initial,final_ports):
    """Choose two original color logical representatives with degree <=3.

    Their supports may change at ablation, but their logical class does not.
    """
    result={}
    for b in 'XZ':
        stabs=[set(t.data_set) for t in initial.tiles if t.basis==b and t.data_set]
        count={q:sum(q in qs for qs in stabs) for q in initial.data_set}
        candidates=set()
        for mask in range(1<<len(stabs)):
            p=set(initial.get_observable_by_basis(0,b).keys())
            for j,qs in enumerate(stabs):
                if mask>>j&1:p.symmetric_difference_update(qs)
            if all(count[q]<3 for q in p):candidates.add(frozenset(p))
        best=None
        for p in candidates:
            for other in candidates:
                if any(count[q]+int(q in p)+int(q in other)>3 for q in initial.data_set):continue
                score=(max(len(p),len(other)),len(p)+len(other),
                       tuple(sorted((q.real,q.imag) for q in p)),tuple(sorted((q.real,q.imag) for q in other)))
                if best is None or score<best[0]:best=(score,(p,other))
        if best is None:raise ValueError(f'no original color boundary ports for {b}')
        result[b]=best[1]
    return result


def code_rank(code):
    data=sorted(code.data_set,key=lambda q:(q.real,q.imag));qi={q:i for i,q in enumerate(data)}
    ranks={b:_rank([sum(1<<qi[q] for q in t.data_set) for t in code.tiles if t.basis==b]) for b in 'XZ'}
    return dict(data=len(data),rank_X=ranks['X'],rank_Z=ranks['Z'],k=len(data)-sum(ranks.values()))


def ablate_color_block(candidate):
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
            if m-4 in greens and (m-3j-2 not in by_m or len(by_m[m-3j-2].data_set)!=5):flags.clear()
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



def contract_unused_surface_sites(target,removed,anchor,*,seed=0,preferred_basis=None,protect_input_channel=False):
    """Classical CSS cellulation contraction; no quantum operation is emitted."""
    import random
    rng=random.Random(seed)
    removed=set(removed)
    assert anchor not in removed
    assert not any(set(p.keys())&removed for pair in target.logicals for p in pair)
    tiles=list(target.tiles)
    history=[]
    pending=sorted(removed,key=lambda q:(abs(q-anchor),q.real,q.imag),reverse=True)
    if seed:rng.shuffle(pending)
    def trial(q,basis):
        opposite=[t for t in tiles if t.basis!=basis and q in t.data_set]
        pivot=opposite[0] if opposite else None
        out=[]
        for t in tiles:
            if t is pivot:continue
            data=set(t.data_set)
            if q in data:
                if t.basis==basis:data.remove(q)
                else:data.symmetric_difference_update(pivot.data_set)
                t=t.with_edits(data_qubits=data,flags=t.flags|{'inplace_modified'})
            if data:out.append(t)
        by_key={}
        for t in out:by_key.setdefault((t.basis,t.data_set),t)
        out=list(by_key.values())
        degrees={b:sum(t.basis==b and anchor in t.data_set for t in out) for b in 'XZ'}
        if not all(degrees.values()):return None
        if protect_input_channel and not anchor_reaches_logical_boundaries(
                gen.StabilizerCode(stabilizers=out,logicals=target.logicals),anchor):return None
        return out,(max(len(t.data_set) for t in out),-sum(degrees.values()))
    while pending:
        progressed=False
        for q in list(pending):
            options=[]
            for b in ('XZ' if rng.randrange(2) else 'ZX'):
                t=trial(q,b)
                if t is not None:options.append((t[1],b,t[0]))
            if not options:continue
            _,b,tiles=min(options,key=lambda v:(v[1]!=preferred_basis,v[0]) if preferred_basis else v[0])
            history.append(dict(xy=[q.real,q.imag],classical_contraction_basis=b))
            pending.remove(q);progressed=True
        if not progressed:raise ValueError('contraction would isolate the replacement site')
    result=gen.StabilizerCode(stabilizers=tiles,logicals=target.logicals)
    result.verify()
    assert result.data_set==target.data_set-removed
    assert code_rank(result)['k']==1
    for b in 'XZ':
        assert all(sum(t.basis==b and q in t.data_set for t in result.tiles)<=2 for q in result.data_set)
    return result,history


@dataclass
class EncodedSiteGraft:
    initial: gen.StabilizerCode
    grown: gen.StabilizerCode
    final: gen.StabilizerCode
    coarse: gen.StabilizerCode
    target: gen.StabilizerCode
    frame: SiteFrame
    anchor: complex
    history: list
    initial_ports: dict
    final_ports: dict
    measurement_pair: tuple = ()
    padding: list = field(default_factory=list)
    reserved_ancillas: frozenset = frozenset()
    preparation_blocks: tuple = ()


def make_encoded_site_graft(d,D,origin,allocation,*,reflected=False,reuse_measurement_pair=False,preferred_contraction_basis=None,protect_input_channel=False):
    """Keep the selected color code and the chosen full-D boundary fixed."""
    from ._regular_layout_graft import target_for_hardware
    frame=SiteFrame(origin)
    initial,final_color=color_ablation(d,frame)
    target=target_for_hardware(D,reflected)
    fp=boundary_ports(final_color);ip=initial_ports(initial,fp)
    assert initial.used_set<=allocation
    # All existing color data and measurement sites remain reserved. The
    # virtual surface site is an algebraic label, never a moved physical state.
    pairs=[(a,a+delta) for a in initial.measure_set for delta in (1,1j)
           if a+delta in initial.measure_set]
    measurement_pair=min(pairs,key=lambda ab:((ab[0].real,ab[0].imag),(ab[1].real,ab[1].imag)))
    reserved=(initial.data_set|set(measurement_pair) if reuse_measurement_pair else
              initial.used_set|(final_color.measure_set&allocation))
    anchors=sorted(initial.data_set&target.data_set,key=lambda q:(q.real,q.imag))
    failures=[]
    chosen=None
    for _,_,pair in logical_choices(target):
        if any(set(p.keys())&reserved for p in pair):continue
        base=gen.StabilizerCode(stabilizers=target.stabilizers,logicals=[pair])
        for anchor in anchors:
            removed=(target.data_set&reserved)-{anchor}
            for seed in range(4):
                try:
                    coarse,history=contract_unused_surface_sites(base,removed,anchor,seed=seed,preferred_basis=preferred_contraction_basis,protect_input_channel=protect_input_channel)
                    chosen=(anchor,coarse,history);break
                except ValueError as ex:failures.append(str(ex))
            if chosen:break
        if chosen:break
    if not chosen:raise ValueError('no connected exterior contraction: '+str(failures[-3:]))
    anchor,coarse,history=chosen
    def embed(color,ports):
        tiles=list(color.tiles);used={'X':0,'Z':0}
        for index,t in enumerate(coarse.tiles):
            t=t.with_edits(flags=t.flags|{f'inplace_outer_id={index}'})
            if anchor in t.data_set:
                k=used[t.basis];used[t.basis]+=1
                assert k<2
                t=t.with_edits(data_qubits=(t.data_set-{anchor})|ports[t.basis][k],
                    flags=t.flags|{'inplace_modified','inplace_color_joint'})
            tiles.append(t)
        return gen.StabilizerCode(stabilizers=tiles,logicals=coarse.logicals)
    grown,final=embed(initial,ip),embed(final_color,fp)
    for code,limit,k in [(grown,3,1),(final,2,{3:1,5:2}[d])]:
        code.verify()
        assert code.data_set<=allocation
        assert initial.data_set<=code.data_set
        assert code_rank(code)['k']==k
        for b in 'XZ':
            assert all(sum(t.basis==b and q in t.data_set for t in code.tiles)<=limit for q in code.data_set)
    assert grown.data_set==final.data_set
    return EncodedSiteGraft(initial,grown,final,coarse,target,frame,anchor,history,ip,fp,measurement_pair,
                            reserved_ancillas=frozenset(reserved-initial.data_set))


def exact_graphlike_target_distance(code,basis):
    """Exact minimum weight of a pure Pauli flipping the protected logical.

    Same-syndrome boundary ends are joined to one virtual node. A two-sheet
    graph tracks parity against the opposite protected logical. The shortest
    odd closed walk gives an independently checked undetectable logical.
    Extra auxiliary logicals are allowed, as in the approved d5 endpoint.
    """
    import heapq
    data=sorted(code.data_set,key=lambda q:(q.real,q.imag))
    other='Z' if basis=='X' else 'X'
    checks=[t for t in code.tiles if t.basis==other and t.data_set]
    obs=set(code.get_observable_by_basis(0,other).keys())
    boundary=len(checks);adj=[[] for _ in range(boundary+1)]
    witness=set(code.get_observable_by_basis(0,basis).keys());best=len(witness)
    for j,q in enumerate(data):
        nodes=[i for i,t in enumerate(checks) if q in t.data_set]
        assert len(nodes)<=2
        parity=int(q in obs)
        if not nodes:
            if parity:return dict(distance=1,exact=True,witness_xy=[[q.real,q.imag]])
            continue
        if len(nodes)==1:nodes.append(boundary)
        u,v=nodes
        adj[u].append((v,parity,j));adj[v].append((u,parity,j))
    for source in range(len(adj)):
        start=(source,0);dist={start:0};prev={};queue=[(0,source,0)]
        while queue:
            length,u,parity=heapq.heappop(queue)
            if length>=best:break
            if dist.get((u,parity))!=length:continue
            if u==source and parity:
                state=(u,parity);qs=set()
                while state!=start:
                    before,j=prev[state];qs.symmetric_difference_update([data[j]]);state=before
                assert 0<len(qs)<=length
                best=len(qs);witness=qs;break
            for v,flip,j in adj[u]:
                state=(v,parity^flip);length2=length+1
                if length2<best and length2<dist.get(state,best):
                    dist[state]=length2;prev[state]=((u,parity),j)
                    heapq.heappush(queue,(length2,*state))
    assert all(len(witness&t.data_set)%2==0 for t in checks)
    assert len(witness&obs)%2==1
    return dict(distance=best,exact=True,witness_xy=[[q.real,q.imag] for q in sorted(witness,key=lambda q:(q.real,q.imag))])


def _tile_identity(tile):
    return next((f for f in tile.flags if f.startswith(('inplace_outer_id=','inplace_padding_id='))),None)


def subdivide_exterior_edge(code,parent,extra,error_basis,index,measurement_site,chosen_identity):
    """Lengthen one syndrome-graph edge using one unused hardware qubit.

    This is a static code extension, shared by graft and ablated code. New
    exterior data are initialized in the FIRST full-D graft, not grown later.
    """
    opposite='Z' if error_basis=='X' else 'X'
    tiles=[]
    for tile in code.tiles:
        data=set(tile.data_set)
        if parent in data:
            if tile.basis==error_basis:data.add(extra)
            elif _tile_identity(tile)==chosen_identity:
                data.remove(parent);data.add(extra)
            tile=tile.with_edits(data_qubits=data,flags=tile.flags|{'inplace_modified'})
        tiles.append(tile)
    tiles.append(gen.Tile(data_qubits=[parent,extra],bases=opposite,measure_qubit=measurement_site,
        flags={f'basis={opposite}','inplace_modified',f'inplace_padding_id={index}'}))
    logicals=[]
    for pair in code.logicals:
        pp=[]
        for p in pair:
            d=dict(p.items())
            if d.get(parent)==error_basis:d[extra]=error_basis
            pp.append(gen.PauliMap(d))
        logicals.append(tuple(pp))
    result=gen.StabilizerCode(stabilizers=tiles,logicals=logicals)
    result.verify()
    return result


def pad_within_fixed_domain(graft,allocation,*,D,limit=160):
    """Restore target static distance using only spare sites inside the same D.

    Added data and stabilizers are present throughout the full-D graft, before
    ablation. IC data are never subdivided, reset, measured out, or relocated.
    """
    g=replace(graft,padding=list(graft.padding))
    assert g.measurement_pair
    uv=lambda q:((q.real-q.imag)/2,(q.real+q.imag)/2)
    for _ in range(limit+1):
        distances={b:exact_graphlike_target_distance(g.final,b) for b in 'XZ'}
        deficient=[b for b in 'XZ' if distances[b]['distance']<D]
        if not deficient:return g,distances
        if len(g.padding)>=limit:raise ValueError('in-domain distance padding limit reached')
        b=min(deficient,key=lambda b:(distances[b]['distance'],b))
        witness=[complex(*q) for q in distances[b]['witness_xy']]
        free=allocation-g.grown.data_set-g.reserved_ancillas-set(g.measurement_pair)
        candidates=[]
        for parent in witness:
            if parent in g.initial.data_set:continue
            for delta in (1,-1,1j,-1j):
                extra=parent+delta;u,v=uv(extra)
                if extra not in free or not (0<=u<=D-1 and 0<=v<=D-1):continue
                distance=min(abs(parent-q) for q in g.initial.data_set)
                candidates.append(((distance,parent.real,parent.imag,extra.real,extra.imag),parent,extra))
        if not candidates:raise ValueError('no free adjacent in-domain site on a short logical witness')
        _,parent,extra=min(candidates)
        opposite='Z' if b=='X' else 'X'
        choices=[_tile_identity(t) for t in g.final.tiles if t.basis==opposite and parent in t.data_set]
        assert choices and None not in choices
        identity=min(choices)
        index=len(g.padding)
        grown=subdivide_exterior_edge(g.grown,parent,extra,b,index,g.measurement_pair[0],identity)
        final=subdivide_exterior_edge(g.final,parent,extra,b,index,g.measurement_pair[0],identity)
        assert code_rank(grown)['k']==1
        assert code_rank(final)['k']==code_rank(g.final)['k']
        for basis in 'XZ':
            assert all(sum(t.basis==basis and q in t.data_set for t in final.tiles)<=2 for q in final.data_set)
        g.padding.append(dict(parent_xy=[parent.real,parent.imag],extra_xy=[extra.real,extra.imag],
                              lengthened_error_basis=b,changed_check=identity))
        g=replace(g,grown=grown,final=final)
    raise AssertionError('unreachable')


def anchor_reaches_logical_boundaries(code,anchor):
    """Reject a virtual input stranded in a stabilizer-only graph component.

    For each CSS syndrome graph, its edge must lie in an unbalanced (protected
    logical parity) biconnected block. Actual X/Y/Z flow verification remains
    required; this graph precondition does not replace it.
    """
    import networkx as nx
    data=sorted(code.data_set,key=lambda q:(q.real,q.imag))
    if anchor not in code.data_set:return False
    for b in 'XZ':
        other='Z' if b=='X' else 'X'
        checks=[t for t in code.tiles if t.basis==other and t.data_set]
        observable=set(code.get_observable_by_basis(0,other).keys())
        graph=nx.Graph();anchor_node=None
        for j,q in enumerate(data):
            ends=[k for k,t in enumerate(checks) if q in t.data_set]
            if len(ends)>2:raise ValueError('expected the exterior surface syndrome graph')
            if not ends:
                if q==anchor:return False
                continue
            if len(ends)==1:ends.append(-1)
            node=len(checks)+j
            if q==anchor:anchor_node=node
            graph.add_edge(ends[0],node,parity=int(q in observable))
            graph.add_edge(node,ends[1],parity=0)
        reachable=False
        for block in nx.biconnected_components(graph):
            if anchor_node not in block:continue
            labels={anchor_node:0};stack=[anchor_node]
            while stack and not reachable:
                u=stack.pop()
                for v in graph[u]:
                    if v not in block:continue
                    sign=labels[u]^graph[u][v]['parity']
                    if v in labels:
                        if labels[v]!=sign:reachable=True;break
                    else:labels[v]=sign;stack.append(v)
            if reachable:break
        if not reachable:return False
    return True
