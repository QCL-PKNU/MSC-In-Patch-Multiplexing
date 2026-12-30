"""Fixed-gap certificate, extracted without numerical changes from the validated engine.

See reproduction/experiments/source_provenance.json and code/LICENSE.
"""
import math
import numpy as np

def weights(g,base,changes,mandatory,db,logical):
    # Each hypothesis is evaluated in both parity sectors. The extra vertices
    # all have zero syndrome. Original detector indices are unchanged.
    n=len(changes)
    out=np.empty((n,2),float)
    for j in range(0,n,128):
        z=changes[j:j+128]
        x=np.zeros((len(z)*2,g.num_detectors),np.uint8)
        x[:,:len(base)]=base
        for k,(ids,cost) in enumerate(z):
            x[2*k:2*k+2,list(ids)]^=1
        x[1::2,logical]^=1
        _,w=g.decode_batch(np.packbits(x,axis=1,bitorder='little'),bit_packed_shots=True,
                    bit_packed_predictions=True,return_weights=True)
        out[j:j+len(z)]=w.reshape(-1,2)*db+np.array([a[1] for a in z])[:,None]+mandatory
    return out


def relax(factory,remaining,scale,logical):
    # Preserve the base graph, including parallel-edge handling and weight
    # normalization. Each new path has a private degree-two middle vertex.
    g=factory()
    assert g.num_detectors==logical+1 and g.num_nodes==g.num_detectors
    aux=g.num_detectors
    for options in remaining:
        for change,delta in options:
            if not change:continue
            pattern=sorted(change)
            if len(pattern)%2:pattern.append(None)
            price=delta/(len(pattern)//2)
            # Clamp for a one-sided safety margin below the true additional cost.
            # Base matcher has edges above 1.0, hence the weight scale cannot grow.
            cost=min(1.0,max(0.,price/scale-0.001))
            for u,v in zip(pattern[::2],pattern[1::2]):
                g.add_edge(u,aux,weight=cost)
                if v is None:g.add_boundary_edge(aux,weight=0.)
                else:g.add_edge(aux,v,weight=0.)
                aux+=1
    assert g.num_detectors==aux
    return g


def expand(children,choices):
    out={}
    for ids,base in children:
        for ch,d in choices:
            key=ch^ids
            out[key]=min(out.get(key,math.inf),base+d)
    return list(out.items())


def classify(lo,hi,cut):
    if hi[0]+cut<=lo[1]:return 0
    if hi[1]+cut<=lo[0]:return 1
    if hi[0]<lo[1]+cut and hi[1]<lo[0]+cut:return -1
    return None


def certificate(dec,sy,factory,cut=20):
    m=dec.meta
    logical=m['compiled']-1
    assert m['byte']==1<<(logical%8)
    assert len(sy)==m['nd'] and not sy[m['fixed']].any()
    x=np.zeros(m['compiled'],np.uint8)
    x[:len(sy)]=sy
    mandatory=0.
    groups=[]
    for f in m['soft']:
        if not sy[f]:continue
        a=sorted(((det^({logical} if obs else set()),w) for det,obs,w in dec.records[f]),key=lambda v:v[1])
        b,w0=a[0]
        mandatory+=w0
        x[list(b)]^=1
        group=[(frozenset(d^b),max(0.,w-w0)) for d,w in a]
        groups.append(group)
    assert not x[m['soft']].any() and len(groups)>0
    # Resolve larger non-graphlike effects early. Ordering does not change the solution.
    groups.sort(key=lambda g:(-max(len(s) for s,w in g),len(g)))
    parts=[(frozenset(),0.)]
    lo=np.array([0.,0.])
    hi=np.full(2,np.inf)
    remaining=math.prod(map(len,groups))
    work=0
    for depth in range(len(groups)+1):
        # All other flags set to their locally least costly mechanisms is feasible.
        direct=weights(dec.graph,x,parts,mandatory,m['db'],logical)
        hi=np.minimum(hi,np.min(direct,axis=0))
        work+=len(parts)
        if depth==len(groups):
            lo=hi.copy()
            break
        g=relax(factory,groups[depth:],m['db'],logical)
        lb=weights(g,x,parts,mandatory,m['db'],logical)
        # All added path prices were rounded down, and original edge weights
        # remain identical. An extra 0.01 dB covers floating-point summation.
        lb-=.01
        assert np.all(lb<=direct+1e-6),(lb-direct).max()
        lo=np.maximum(lo,np.minimum(hi,lb.min(axis=0)))
        if classify(lo,hi,cut) is not None:break
        useful=[a for a,b in zip(parts,lb) if (b<hi).any()]
        if not useful:
            lo=hi.copy()
            break
        parts=expand(useful,groups[depth])
    decision=classify(lo,hi,cut)
    assert decision is not None and np.all(lo<=hi+1e-6)
    return dict(decision=decision,depth=depth,work=work,paths=remaining,
                lo=lo.tolist(),hi=hi.tolist(),signed_min=float(lo[1]-hi[0]),signed_max=float(hi[1]-lo[0]))



import time

def relaxed(factory,remaining,scale,logical):
    g=factory()
    aux=g.num_detectors
    assert g.num_nodes==aux==logical+1
    path={}
    for group in remaining:
        for change,diff in group:
            ids=sorted(change)
            if len(ids)%2:ids.append(None)
            if not ids:continue
            price=max(0.,diff/scale/(len(ids)//2)-.001)
            for u,v in zip(ids[::2],ids[1::2]):path[(u,v)]=min(path.get((u,v),math.inf),price)
    for (u,v),c in path.items():
        n=max(2,math.ceil(c))
        for i in range(n-1):
            g.add_edge(u,aux,weight=c/n)
            u=aux
            aux+=1
        if v is None:g.add_boundary_edge(u,weight=c/n)
        else:g.add_edge(u,v,weight=c/n)
    assert g.num_detectors==aux
    return g


def join(options):
    key=frozenset()
    val=0.
    for s,w in options:key=key^s;val+=w
    return key,val


def focus_certificate(dec,sy,factory):
    start=time.monotonic()
    m=dec.meta
    l=m['compiled']-1
    x=np.zeros(l+1,np.uint8)
    x[:len(sy)]=sy
    groups=[]
    base=0.
    for f in m['soft']:
        if not sy[f]:continue
        a=sorted([(det^({l} if obs else set()),w) for det,obs,w in dec.records[f]],key=lambda v:v[1])
        b,w0=a[0]
        base+=w0
        x[list(b)]^=1
        groups.append([(frozenset(d^b),max(0.,w-w0)) for d,w in a])
    assert not x[m['fixed']+m['soft']].any()
    paths=math.prod(map(len,groups))
    groups.sort(key=lambda h:max((len(set(np.flatnonzero(x))&s) for s,w in h)),reverse=True)
    choices=[g[0] for g in groups]
    hi=np.full(2,np.inf)
    work=0
    for i,opts in enumerate(groups):
        a=join(choices[:i]+choices[i+1:])
        allopts=[(a[0]^ids,a[1]+w) for ids,w in opts]
        v=weights(dec.graph,x,allopts,base,m['db'],l)
        work+=len(v)
        hi=np.minimum(hi,v.min(axis=0))
        choices[i]=opts[v.min(axis=1).argmin()]
    fixed=classify(hi,hi,20)
    need=np.array([-math.inf,hi[0]+20]) if fixed==0 else (np.array([hi[1]+20,-math.inf]) if fixed==1 else hi[::-1]-20)
    items=[(frozenset(),0.)]
    mins=np.full(2,np.inf)
    stats=[]
    for i in range(len(groups)+1):
        full=i==len(groups)
        g=dec.graph if full else relaxed(factory,groups[i:],m['db'],l)
        lower=weights(g,x,items,base,m['db'],l)-(0 if full else .01)
        work+=len(items)
        use=(lower<=need+1e-7).any(axis=1)
        if (~use).any():mins=np.minimum(mins,lower[~use].min(axis=0))
        stats.append([i,len(items),int(use.sum()),lower.min(axis=0).tolist(),time.monotonic()-start])
        pass  # Progress records are owned by the portable block runner.
        if (not use.any()) or full:
            if full:mins=np.minimum(mins,lower.min(axis=0))
            break
        items=expand([z for z,b in zip(items,use) if b],groups[i])
    assert np.all(mins<=hi+1.e-6)
    decision=classify(mins,hi,20)
    if decision is None and i == len(groups):
        hi = np.minimum(stats[-1][3], hi)
        assert np.all(mins <= hi + 1e-6)
        decision = classify(mins, hi, 20)
    return dict(decision=decision,depth=i,work=work,paths=paths,lo=mins.tolist(),hi=hi.tolist(),
        signed_min=float(mins[1]-hi[0]),signed_max=float(hi[1]-mins[0]),seconds=time.monotonic()-start)
