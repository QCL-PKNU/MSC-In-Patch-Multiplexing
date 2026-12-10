"""Experimental verified-cat parity circuits. Not adopted without full audit.

Fresh cat ancillas are verified before one cat endpoint is assigned to each checked data
qubit. Remote cat preparation/verification uses explicit dirty bridges, so its
noise is still included in the physical audit. This is a NEW circuit design.
"""
from dataclasses import dataclass,replace
import gen,stim
from ._anchored_graft import AnchoredGraftCandidate,SeamCheck
from ._direct_graft import make_direct_graft_round
from ._inplace_encoded_site_circuit import shortest_path,bridge_indices

@dataclass(frozen=True)
class VerifiedCatCheck(SeamCheck):
    data_order: tuple=()
    cat_order: tuple=()
    verifier: complex=0j
    preparation_paths: tuple=()
    verification_paths: tuple=()
    data_paths: tuple=()


def verified_cat_candidate(graft,base,allocation,*,avoid_ic=True,avoid_resources=True):
    data=set(base.data);free=set(allocation)-data
    protected=set(graft.initial.data_set) if avoid_ic else set()
    if avoid_resources:protected|=set().union(*graft.preparation_blocks)
    result=[]
    for check in base.added:
        order=sorted(check.data,key=lambda q:(sum(q+d in free for d in (1,-1,1j,-1j)),q.real,q.imag))
        choices={}
        for q in order:
            options=[]
            for a in sorted(free,key=lambda z:(abs(z-q),z.real,z.imag)):
                try:shortest_path(a,q,allocation,avoid=protected-{q})
                except ValueError:continue
                options.append(a)
                if len(options)==40:break
            choices[q]=options
        trials=0;found=None
        def try_assignment(cats):
            nonlocal trials
            trials+=1
            if trials>2000:return None
            catset=set(cats)
            try:data_paths=tuple(shortest_path(a,q,allocation,avoid=(protected-{q})|(catset-{a})) for a,q in zip(cats,order))
            except ValueError:return None
            # A root near all cats makes preparation and verification shorter.
            for root in sorted(catset,key=lambda r:sum(abs(r-q) for q in cats)):
                try:prep=[shortest_path(root,q,allocation,avoid=protected|(catset-{root,q})) for q in cats if q!=root]
                except ValueError:continue
                for verifier in sorted(free-catset,key=lambda r:sum(abs(r-q) for q in cats)):
                    try:paths=[shortest_path(verifier,q,allocation,avoid=protected|(catset-{q})) for q in cats]
                    except ValueError:continue
                    return root,verifier,tuple(prep),tuple(paths),data_paths
            return None
        def search(k,cats):
            nonlocal found
            if trials>2000:return False
            if k==len(order):
                info=try_assignment(cats)
                if info is None:return False
                found=(tuple(cats),info);return True
            for q in choices[order[k]]:
                if q not in cats and search(k+1,[*cats,q]):return True
            return False
        # Randomized finite search avoids spending the entire budget on one
        # blocked nearest-ancilla assignment. The returned paths are explicit.
        import random
        rng=random.Random(20261208)
        for attempt in range(1000):
            cats=[]
            for q in order:
                options=[a for a in choices[q] if a not in cats]
                if not options:break
                n=min(len(options),8 if attempt<50 else 24 if attempt<200 else 40)
                cats.append(options[rng.randrange(n)])
            if len(cats)!=len(order):continue
            info=try_assignment(cats)
            if info is not None:found=(tuple(cats),info);break
        if found is None:raise ValueError(f'no verified-cat layout for {check.basis} {order}')
        cats,(root,verifier,prep,paths,data_paths)=found
        # Keep the preparation root first; data association is reordered too.
        data_path_by_cat={path[0]:path for path in data_paths}
        pairs=sorted(zip(cats,order),key=lambda pair:(pair[0]!=root,pair[0].real,pair[0].imag))
        cats,order=tuple(a for a,q in pairs),tuple(q for a,q in pairs)
        path_by_end={path[-1]:path for path in paths}
        result.append(VerifiedCatCheck(check.basis,check.data,tuple([*cats,verifier]),order,cats,verifier,prep,tuple(path_by_end[q] for q in cats),tuple(data_path_by_cat[q] for q in cats)))
    return replace(base,added=result)


def make_verified_cat_round(candidate,*,verification_rounds=2):
    from cultiv._decoding._shared_qubit_sampler import _to_physical_frame,_as_circuit
    fixed=make_direct_graft_round(replace(candidate,added=[]))
    qs=set(fixed.q2i)
    for t in candidate.added:
        qs|=set(t.cat_order)|{t.verifier}|set(t.data_order)
        qs|={q for p in (*t.preparation_paths,*t.verification_paths,*t.data_paths) for q in p}
    b=gen.Builder.for_qubits(qs);remap={i:b.q2i[q] for q,i in fixed.q2i.items()}
    b.circuit+=_as_circuit(_to_physical_frame(fixed.circuit.flattened(),remap,0,0));b.append('TICK')
    def op(name,targets):b.append(name,targets,measure_key_func=None);b.append('TICK')
    def bridge(path,reverse=False):
        for i in bridge_indices(len(path)-1):
            p,q=path[i:i+2];op('CX',[(q,p) if reverse else (p,q)])
    for t in candidate.added:
        cats=t.cat_order;root=cats[0];v=t.verifier
        op('RX' if t.basis=='X' else 'R',[root])
        op('R' if t.basis=='X' else 'RX',list(cats[1:]))
        for path in t.preparation_paths:bridge(path,reverse=t.basis=='Z')
        # Every adjacent abstract cat pair is checked twice before data use.
        # These are deterministic resource flags, not additional logical cuts.
        for _ in range(verification_rounds):
            for k in range(1,len(cats)):
                op('R' if t.basis=='X' else 'RX',[v])
                for path in (t.verification_paths[k-1],t.verification_paths[k]):bridge(path,reverse=t.basis=='X')
                b.append('M' if t.basis=='X' else 'MX',[v],measure_key_func=None)
                b.circuit.append('DETECTOR',[stim.target_rec(-1)],[v.real,v.imag,0,-1,-9]);b.append('TICK')
        for path in t.data_paths:bridge(path,reverse=t.basis=='Z')
        op('MX' if t.basis=='X' else 'M',list(cats))
    flows=[]
    for basis,qs in candidate.all_checks:
        p=gen.PauliMap({q:basis for q in qs})
        flows.extend([gen.Flow(start=p,measurement_indices='auto',center=0),gen.Flow(end=p,measurement_indices='auto',center=0)])
    for basis in 'XZ':flows+=candidate.fixed.auto_obs_passthrough_flows(obs_basis=basis)
    result=gen.Chunk(circuit=b.circuit,q2i=b.q2i,flows=flows);result.verify();return result
