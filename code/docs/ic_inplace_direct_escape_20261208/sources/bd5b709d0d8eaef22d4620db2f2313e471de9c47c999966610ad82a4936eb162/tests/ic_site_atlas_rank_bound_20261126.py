"""Necessary rank bound for any commuting subset of the candidate Pauli span.

For CSS spaces of ranks rX,rZ with X/Z pairing matrix of rank c, the
alternating form on their direct sum has rank 2c. Its radical has dimension
rX+rZ-2c, so every isotropic subspace has dimension <= rX+rZ-c.
This bound allows arbitrary products of candidate checks and is therefore
an upper bound even before the circuit/degree/channel restrictions.
"""
def basis(rows):
    pivots={}
    for value in rows:
        while value:
            p=value.bit_length()-1
            if p in pivots:value^=pivots[p]
            else:pivots[p]=value;break
    return list(pivots.values())

def bound_from_rows(xs,zs):
    xb=basis(xs);zb=basis(zs)
    pairing=[sum(((x&z).bit_count()%2)<<j for j,z in enumerate(zb)) for x in xb]
    cross=len(basis(pairing))
    return dict(X_span_rank=len(xb),Z_span_rank=len(zb),pairing_rank=cross,
                maximum_commuting_rank_upper=len(xb)+len(zb)-cross)

def candidate_bound(candidate,final_candidate):
    qi={q:i for i,q in enumerate(candidate.data)}
    fixed=[(t.basis,t.data_set) for t in candidate.fixed.tiles if t.data_set]
    final=[(t.basis,t.data_set) for t in final_candidate.fixed.tiles if t.data_set]
    pool=[t for t in candidate.pool if not any(t.basis!=b and len(t.data&qs)%2 for b,qs in final)]
    rows=[*fixed,*[(t.basis,t.data) for t in pool]]
    xs=[sum(1<<qi[q] for q in qs) for b,qs in rows if b=='X']
    zs=[sum(1<<qi[q] for q in qs) for b,qs in rows if b=='Z']
    r=bound_from_rows(xs,zs)
    r.update(data_qubits=len(qi),required_rank=len(qi)-1,
        candidate_checks=len(pool),fixed_checks=len(fixed))
    r['full_rank_impossible_in_this_pool']=r['maximum_commuting_rank_upper']<r['required_rank']
    return r
