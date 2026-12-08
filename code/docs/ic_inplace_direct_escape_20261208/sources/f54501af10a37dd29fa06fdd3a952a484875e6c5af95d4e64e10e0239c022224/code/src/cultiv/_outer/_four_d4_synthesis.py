"""D4 synthesis with global R-b constraints instead of subset-only cuts.

R-b is equivalent to: for each w orthogonal to U and T, there is a strip
vector x_w with A_selected x_w = B_selected w. This follows from the
left-nullspace solvability criterion. A failing Pi vector supplies w.
Thus one counterexample constrains all future selections, not just one set.
No scientific or geometric acceptance condition is weakened.
"""

import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def solve(alg, witnesses, *, time_limit=30):
    J, K, ns, pn = len(alg.a), len(alg.u), len(alg.strip), len(alg.pn)
    Q = ns+pn
    centres = alg.dom['centres_of']
    sites = sorted(set(alg.strip) | {q for row in centres for q in row})
    ridx = {q: i for i, q in enumerate(sites)}
    R = len(sites)
    s0, a0 = J+K+Q, J+K+Q+R
    start = J+K+Q+2*R
    # Share parity variables between candidates with identical strip support.
    # The old per-candidate conditional parity formulation duplicated thousands
    # of integer variables on the actual domains.
    groups = sorted({a for a in alg.a if a.bit_count() > 1})
    group_index = {a: i for i, a in enumerate(groups)}
    stride = ns+2*len(groups)
    nv = start+len(witnesses)*stride
    lower, upper, ri, cj, values = [], [], [], [], []
    def constraint(row, lo=-np.inf, hi=0):
        r = len(lower)
        for j, v in row.items():
            if v:
                ri.append(r)
                cj.append(j)
                values.append(v)
        lower.append(lo)
        upper.append(hi)
    degree = []
    for i in range(Q):
        row = {j: 1 for j in range(J) if (alg.a[j] | (alg.b[j] << ns)) >> i & 1}
        if i >= ns:
            row.update({J+k: 1 for k, u in enumerate(alg.u) if u >> (i-ns) & 1})
        degree.append(len(row))
        row[J+K+i] = -2
        target = alg.t >> (i-ns) & 1 if i >= ns else 0
        constraint(row, target, target)
    # Selection equals its R-a combination coefficient: removing unused
    # selected rows preserves R-a, hereditary R-b and every role constraint.
    for j in range(J):
        for q in centres[j]:
            constraint({j: 1, a0+ridx[q]: -1})
        for q in alg.strip_of[j]:
            constraint({j: 1, s0+ridx[q]: -1})
    for q, i in ridx.items():
        constraint({s0+i: 1, a0+i: 1}, hi=1)
        users = {j: 1 for j in range(J) if q in centres[j]}
        if users:
            constraint(users, hi=alg.capacity)
    ub = [1]*(J+K)+[max(v//2+1, 1) for v in degree]+[1]*(2*R)
    for k, witness in enumerate(witnesses):
        if any((witness & u).bit_count() % 2 for u in alg.u+[alg.t]):
            raise ValueError('R-b witness is not orthogonal to U and T')
        x0 = start+k*stride
        v0, k0 = x0+ns, x0+ns+len(groups)
        ub.extend([1]*ns+[1]*len(groups)+[a.bit_count()//2 for a in groups])
        for i, q in enumerate(alg.strip):
            constraint({x0+i: 1, s0+ridx[q]: -1})
        for i, a in enumerate(groups):
            row = {x0+j: 1 for j in range(ns) if a >> j & 1}
            row[v0+i], row[k0+i] = -1, -2
            constraint(row, 0, 0)
        for j, a in enumerate(alg.a):
            rhs = (alg.b[j] & witness).bit_count() % 2
            if not a:
                if rhs:
                    constraint({j: 1})
                continue
            parity = x0+a.bit_length()-1 if a.bit_count() == 1 else v0+group_index[a]
            # z_j => parity(a_j*x_w) == b_j*w.
            constraint({j: 1, parity: -1 if rhs else 1}, hi=0 if rhs else 1)
    matrix = coo_matrix((values, (ri, cj)), shape=(len(lower), nv)).tocsc()
    result = milp(np.array([1.]*J+[0.]*(nv-J)), integrality=np.ones(nv),
                  bounds=Bounds(np.zeros(nv), np.array(ub)),
                  constraints=LinearConstraint(matrix, np.array(lower), np.array(upper)),
                  options={'time_limit': time_limit, 'disp': False})
    info = {'status': int(result.status), 'message': str(result.message), 'objective': result.fun,
            'optimal': result.status == 0, 'dual_bound': getattr(result, 'mip_dual_bound', None),
            'gap': getattr(result, 'mip_gap', None), 'global_R_b_constraints': len(witnesses),
            'variables': nv, 'constraints': len(lower)}
    if result.x is None:
        return None, info
    selected = [j for j in range(J) if result.x[j] > .5]
    if not alg.roles_ok(selected) or not alg.r_a(selected):
        raise ValueError('solver failed exact R-a/role verification')
    # Independently check the existence of each required deformation over GF(2).
    for w in witnesses:
        rhs = sum(((alg.b[j] & w).bit_count() % 2) << i for i, j in enumerate(selected))
        if fs.solve_gf2([alg.a[j] for j in selected], rhs, ns) is None:
            raise ValueError('solver failed exact global R-b constraint verification')
    return selected, info


def search(dom, *, iterations=50, time_limit=30, checkpoint=None):
    from cultiv._outer import _four_d4_algebra
    alg = d4.Algebra(dom)
    # Sparse physical X stabilizers and X_P X_N span (U+<T>) perpendicular.
    # Prefer these to dense elimination vectors, while independently checking
    # completeness against the generic nullspace dimension.
    mask = lambda pauli: sum(1 << alg.pidx[fs._k(q)] for q, _ in pauli)
    physical = [mask(t.pauli) for code in (dom['pw'], dom['nw']) for t in code.tiles if t.basis == 'X']
    physical.append(mask(dom['pw'].logical_x) ^ mask(dom['nw'].logical_x))
    pivots, annihilator = {}, []
    for v in sorted(set(physical), key=lambda x: (x.bit_count(), x)):
        r, _ = fs._reduce(pivots, v)
        if r:
            pivots[r.bit_length()-1] = (r, 0)
            annihilator.append(v)
    generic = ci.gf2_nullspace(alg.u+[alg.t], len(alg.pn))
    if len(annihilator) != len(generic) or any((w & u).bit_count() % 2 for w in annihilator for u in alg.u+[alg.t]):
        raise ValueError('physical R-b witness basis incomplete or nonorthogonal')
    annihilator.sort(key=lambda w: (sum((b & w).bit_count() % 2 for b in alg.b), w.bit_count(), w))
    key = ci._sha(json.dumps({
        'domain': fs.domain_digest(dom), 'roles': dom['centres_of'],
        'source': SOURCE_SHA256,
        'primitive_source': d4.SOURCE_SHA256,
        'algebra_source': _four_d4_algebra.SOURCE_SHA256,
        'inputs': [ci.code_json(dom['pw']), ci.code_json(dom['nw'])],
        'strip': dom['strip'], 'time_limit': time_limit,
    }, sort_keys=True))
    state = {'status': 'searching', 'witnesses': [], 'history': [], 'physical_acceptance': False,
             'key': key, 'domain_digest': fs.domain_digest(dom), 'coverage': dom['coverage']}
    if checkpoint is not None and Path(checkpoint).exists():
        state = json.loads(Path(checkpoint).read_text())
        if state.get('key') != key:
            raise ValueError('search checkpoint source, domain or roles changed')
        if state['status'] == 'algebraic_candidate' or state['history'][-1]['solver']['status'] == 2:
            return state
        state['status'] = 'searching'
    def persist():
        if checkpoint is not None:
            path = Path(checkpoint)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, indent=2)+'\n')
            tmp.replace(path)
    for iteration in range(iterations):
        selected, solver = solve(alg, state['witnesses'], time_limit=time_limit)
        state['history'].append({'iteration': len(state['history'])+1, 'selected': selected, 'solver': solver,
                                 'time_limit': time_limit})
        if selected is None:
            state.update(status='unresolved', reason='no MILP incumbent; not an impossibility certificate')
            persist()
            return state
        bad_pi = [v for v, _ in alg.pi(selected) if fs._reduce(alg.piv_ut, v)[0]]
        if not bad_pi:
            direct = _four_d4_algebra.tcms_algebra(dom['pw'], dom['nw'], fs.used_strip(dom, [dom['zc'][j] for j in selected]),
                                     [dom['zc'][j] for j in selected])
            if not direct.get('direct_decision') or not direct.get('l1_agrees'):
                raise ValueError('independent merged-code decision disagrees')
            state.update(status='algebraic_candidate', selected=selected,
                         algebra={k: direct[k] for k in ('k', 'in_span', 'r_a', 'r_b', 'l1_agrees',
                                                        'noncommuting_pairs', 'lost_x_stabilisers')})
            persist()
            return state
        for v in bad_pi:
            if any((v & w).bit_count() % 2 for w in state['witnesses']):
                raise ValueError('exact selected Pi violates an already enforced witness')
        for v in bad_pi:
            if any((v & w).bit_count() % 2 for w in state['witnesses']):
                continue
            w = next(w for w in annihilator if (v & w).bit_count() % 2)
            state['witnesses'].append(w)
        persist()
    state.update(status='unresolved', reason='iteration budget exhausted')
    persist()
    return state
