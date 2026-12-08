"""Select an equivalent RGB-compatible check basis; no code-space change."""
import sys,time
import gen
from ._anchored_graft import _add,_reduce
from ._inplace_encoded_site import _tile_identity


def colored_basis(code,*,time_limit=120,pool_limit=900,fix_far_bipartition=False):
    sys.path.insert(0,'/tmp/ic-capacity-scip-20261126')
    from pyscipopt import Model,quicksum
    data=sorted(code.data_set,key=lambda q:(q.real,q.imag));qi={q:i for i,q in enumerate(data)};n=len(data)
    mask=lambda t:sum(1<<qi[q] for q in t.data_set)
    fixed=[t for t in code.tiles if _tile_identity(t) is not None and 'inplace_modified' not in t.flags]
    local=[t for t in code.tiles if t not in fixed]
    # Include unchanged neighboring faces when an equivalent product can
    # reduce a seam support; do not freeze a needlessly bad boundary basis.
    near=set().union(*(t.data_set for t in local))
    movable=[t for t in fixed if len(t.data_set&near)>=2]
    fixed=[t for t in fixed if t not in movable];local+=movable
    pool=[];ranks={};fixed_pivots={}
    for b in 'XZ':
        fp={}
        for t in fixed:
            if t.basis==b:_add(mask(t),fp)
        fixed_pivots[b]=fp
        originals={mask(t) for t in local if t.basis==b}
        combined=dict(fp)
        for v in originals:_add(v,combined)
        ranks[b]=len(combined)-len(fp)
        candidates=set(originals)
        for _ in range(3):
            old=sorted(candidates,key=lambda v:(v.bit_count(),v))
            added=set()
            for i,a in enumerate(old):
                for bb in old[:i]:
                    if (a&bb).bit_count()<2:continue
                    v=a^bb
                    if v and v.bit_count()<=max(12,max(x.bit_count() for x in originals)) and _reduce(v,fp):added.add(v)
            candidates|=added
            candidates=set(sorted(candidates,key=lambda v:(v.bit_count(),v))[:pool_limit])|originals
        pool.extend((b,v) for v in sorted(candidates,key=lambda v:(v.bit_count(),v)) if _reduce(v,fp))
    model=Model();model.hideOutput();model.setIntParam('parallel/maxnthreads',1)
    selected=[model.addVar(vtype='B',obj=v.bit_count()*.001+1) for b,v in pool]
    colors=[[model.addVar(vtype='B') for _ in range(3)] for _ in pool]
    fc=[[model.addVar(vtype='B') for _ in range(3)] for _ in fixed]
    for s,cc in zip(selected,colors):model.addCons(quicksum(cc)==s)
    for cc in fc:model.addCons(quicksum(cc)==1)
    if fix_far_bipartition:
        import networkx as nx
        for b in 'XZ':
            graph=nx.Graph();indices=[i for i,t in enumerate(fixed) if t.basis==b];graph.add_nodes_from(indices)
            for at,i in enumerate(indices):
                for j in indices[:at]:
                    if fixed[i].data_set&fixed[j].data_set:graph.add_edge(i,j)
            labels=nx.algorithms.bipartite.color(graph)
            for i,v in labels.items():model.addCons(fc[i][v]==1)
    for b in 'XZ':model.addCons(quicksum(selected[i] for i,(bb,_) in enumerate(pool) if bb==b)==ranks[b])
    for b in 'XZ':
      for q,k in qi.items():
       for color in range(3):
        terms=[colors[i][color] for i,(bb,v) in enumerate(pool) if bb==b and v>>k&1]
        terms +=[fc[i][color] for i,t in enumerate(fixed) if t.basis==b and q in t.data_set]
        if terms:model.addCons(quicksum(terms)<=1)
    start=time.monotonic();attempts=[]
    while time.monotonic()-start<time_limit:
        model.setRealParam('limits/time',max(.01,time_limit-(time.monotonic()-start)))
        model.setIntParam('limits/solutions',1)
        model.optimize();sol=model.getBestSol();status=str(model.getStatus())
        if sol is None:return None,dict(status=status,pool=len(pool),ranks=ranks,attempts=attempts,seconds=time.monotonic()-start)
        chosen=[i for i,s in enumerate(selected) if model.getSolVal(sol,s)>.5]
        pivots={};cycles=[]
        for t in fixed:
            v=mask(t)<<(n if t.basis=='Z' else 0)
            while v and v.bit_length()-1 in pivots:v^=pivots[v.bit_length()-1][0]
            if v:pivots[v.bit_length()-1]=(v,0)
        for i in chosen:
            b,v=pool[i];v<<=(n if b=='Z' else 0);coeff=1<<i
            while v and v.bit_length()-1 in pivots:
                a,c=pivots[v.bit_length()-1];v^=a;coeff^=c
            if v:pivots[v.bit_length()-1]=(v,coeff)
            else:cycles.append([j for j in chosen if coeff>>j&1])
        attempts.append(dict(status=status,selected=len(chosen),dependencies=len(cycles)))
        if not cycles:
            tiles=list(fixed)
            for i in chosen:
                b,v=pool[i];qs=[q for q,k in qi.items() if v>>k&1]
                tiles.append(gen.Tile(bases=b,data_qubits=qs,measure_qubit=qs[0],flags={'inplace_modified',f'inplace_outer_id={i+10000}'}))
            out=gen.StabilizerCode(stabilizers=tiles,logicals=code.logicals);out.verify()
            for b in 'XZ':
                p={}
                for t in code.tiles:
                    if t.basis==b:_add(mask(t),p)
                assert all(not _reduce(mask(t),p) for t in out.tiles if t.basis==b)
            assert len(pivots)==len(data)-1
            return out,dict(status=status,pool=len(pool),ranks=ranks,attempts=attempts,seconds=time.monotonic()-start)
        model.freeTransform()
        for cycle in cycles:model.addCons(quicksum(selected[i] for i in cycle)<=len(cycle)-1)
        # Matroid rank cuts exclude the ENTIRE dependent span, not just one
        # particular list of generators representing that deficient span.
        for b in 'XZ':
            p=dict(fixed_pivots[b])
            for i in chosen:
                if pool[i][0]==b:_add(pool[i][1],p)
            rank=len(p)-len(fixed_pivots[b])
            if rank<ranks[b]:
                closure=[i for i,(bb,v) in enumerate(pool) if bb==b and not _reduce(v,p)]
                model.addCons(quicksum(selected[i] for i in closure)<=rank)
    return None,dict(status='wall_timeout',pool=len(pool),ranks=ranks,attempts=attempts,seconds=time.monotonic()-start)
