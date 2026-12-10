"""Route/order variants of the existing two-ancilla flagged measurement.

No extra preparation, flag measurement, cat verification, or data qubit is
introduced. Candidate acceptance still requires the unchanged physical audit.
"""
from dataclasses import replace

from ._inplace_encoded_site_circuit import FlaggedPathCheck, shortest_path
from ._inplace_preparation_completion import cat_candidate_without_flag_prerouting


def rerouted_flag_candidate(graft, code, allocation, *, d, D,
                            avoid=(), syndrome_root_only=False, reverse_data_order=False):
    base = cat_candidate_without_flag_prerouting(graft, code, allocation, d=d, D=D)
    data = set(base.data)
    free = set(allocation)-data
    pairs = [(a,a+delta) for a in free for delta in (1,-1,1j,-1j) if a+delta in free]
    protected = set(graft.initial.data_set) | set().union(*graft.preparation_blocks) | set(avoid)
    added = []
    for check in base.added:
        def score(pair):
            ds = [min(abs((q-r).real)+abs((q-r).imag) for r in pair) for q in check.data]
            a,f = pair
            return max(ds),sum(ds),a.real,a.imag,f.real,f.imag
        choices = []
        order = sorted(check.data,key=lambda q:(q.real,q.imag),reverse=reverse_data_order)
        for a,f in sorted(pairs,key=score):
            if {a,f} & set(avoid):
                continue
            paths = []
            for q in order:
                possibilities = []
                for root,other in ((a,f),) if syndrome_root_only else ((a,f),(f,a)):
                    try:
                        possibilities.append(shortest_path(root,q,allocation,
                            avoid=(protected-{q})|{other}))
                    except ValueError:
                        pass
                if not possibilities:
                    break
                paths.append(min(possibilities,key=lambda p:(len(p),tuple((z.real,z.imag) for z in p))))
            if len(paths) == len(order):
                choices.append(((max(map(len,paths)),sum(map(len,paths))),a,f,tuple(paths)))
                if len(choices) >= 8:
                    break
        if not choices:
            raise ValueError(f'No existing-structure route for {check.basis} {order}')
        _,a,f,paths = min(choices,key=lambda c:c[0])
        added.append(FlaggedPathCheck(check.basis,check.data,(a,f),paths))
    result = replace(base,added=added)
    assert tuple(result.all_checks) == tuple(base.all_checks)
    assert result.data == base.data
    return result
