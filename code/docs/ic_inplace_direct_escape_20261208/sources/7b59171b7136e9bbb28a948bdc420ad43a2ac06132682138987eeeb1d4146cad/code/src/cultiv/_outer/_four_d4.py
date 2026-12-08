"""Approved D4 two-centre primitives and finite-domain enumeration.

This module does not relax distance, input, noise or production acceptance.
An algebraic candidate is not an adopted physical seam.
"""

import itertools
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import stim

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan, projected_flows

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def point(q):
    q = tuple(q)
    if len(q) != 2 or any(2*x != int(2*x) for x in q) or int(2*q[0]) % 2 != int(2*q[1]) % 2:
        raise ValueError('site must belong to the integer or half-integer lattice class')
    return q


def adjacent(a, b):
    return abs(a[0]-b[0]) == abs(a[1]-b[1]) == 0.5


@dataclass(frozen=True)
class Primitive:
    a_b: tuple
    a_a: tuple
    s_a: tuple
    s_b: tuple

    @property
    def support(self):
        return frozenset(self.s_a + self.s_b)

    @property
    def ancillas(self):
        return frozenset((self.a_b, self.a_a))

    def validate(self, *, strip, region, live_data, occupied=(), retained_native=False):
        sites = self.support | self.ancillas
        for q in sites:
            point(q)
        if not self.s_a or not self.s_b or len(self.support) != len(self.s_a)+len(self.s_b) or len(self.support) > 6:
            raise ValueError('two nonempty disjoint supports of total weight at most six required')
        if int(2*self.a_b[0]) % 2 != 1 or int(2*self.a_a[0]) % 2 != 0:
            raise ValueError('ancilla lattice classes reversed')
        if not adjacent(self.a_b, self.a_a):
            raise ValueError('ancillas are not unit-diagonal neighbours')
        if self.support & self.ancillas or self.ancillas & (set(live_data) | set(occupied)):
            raise ValueError('ancilla resets live or occupied information')
        if not sites <= set(region):
            raise ValueError('primitive outside the allowed reservation')
        if not self.support <= set(live_data) | set(strip) or (not retained_native and not self.support & set(strip)):
            raise ValueError('support must be data/strip and include a strip site')
        if any(not adjacent(q, self.a_b) for q in self.s_a) or any(not adjacent(q, self.a_a) for q in self.s_b):
            raise ValueError('nonlocal data-ancilla coupling')

    def circuit(self, *, basis, strip, region, live_data, occupied=(), retained_native=False):
        """V-rev: uncompute the first partial parity before reading ancillas."""
        if basis not in ('X', 'Z'):
            raise ValueError('CSS basis required')
        # The override is for re-realizing an existing native Pauli check.
        # New seam-domain enumeration always requires a strip site. The
        # composition adapter binds overrides to the original input codes.
        self.validate(strip=strip, region=region, live_data=live_data, occupied=occupied,
                      retained_native=retained_native)
        data = sorted(self.support)
        positions = data + [self.a_b, self.a_a]
        qi = {q: i for i, q in enumerate(positions)}
        ab, aa = qi[self.a_b], qi[self.a_a]
        circuit = stim.Circuit()
        for q, i in qi.items():
            circuit.append('QUBIT_COORDS', [i], q)
        def layer(name, targets):
            circuit.append(name, targets)
            circuit.append('TICK')
        def cx(control, target):
            layer('CX', [control, target] if basis == 'Z' else [target, control])
        layer('R' if basis == 'Z' else 'RX', [ab, aa])
        for q in self.s_a:
            cx(qi[q], ab)
        for q in self.s_b:
            cx(qi[q], aa)
        cx(ab, aa)
        for q in reversed(self.s_a):
            cx(qi[q], ab)
        layer('M' if basis == 'Z' else 'MX', [aa])
        layer('M' if basis == 'Z' else 'MX', [ab])
        return {'circuit': circuit, 'positions': dict(enumerate(positions)),
                'n_data': len(data), 'parity_record': 0, 'auxiliary_record': 1,
                'record_map': {0: (1, 0)}, 'basis': basis, 'variant': 'V-rev'}


def ideal_parity(n, basis):
    targets = []
    for q in range(n):
        if targets:
            targets.append(stim.target_combiner())
        targets.append((stim.target_x if basis == 'X' else stim.target_z)(q))
    circuit = stim.Circuit()
    circuit.append('MPP', targets)
    return circuit


def verify_primitive(built):
    """Two complete independent paths, including hidden-output elimination."""
    circuit, n = built['circuit'], built['n_data']
    actual, ideal = fs.flow_space(circuit), fs.flow_space(ideal_parity(n, built['basis']))
    if actual['status'] != 'complete' or ideal['status'] != 'complete':
        return {'ok': False, 'reason': 'independent complete flow paths unavailable',
                'actual': actual['status'], 'ideal': ideal['status']}
    paths = {}
    for key in ('flows', 'stim_flows'):
        projected = projected_flows(actual[key], built['record_map'], [], circuit.num_qubits, n)
        a, b = SignedSpan(projected, circuit.num_qubits), SignedSpan(ideal[key], circuit.num_qubits)
        forward = all(a.member(f) == 'signed' for f in ideal[key])
        reverse = all(b.member(f) == 'signed' for f in projected)
        raw = SignedSpan(actual[key], circuit.num_qubits)
        auxiliary = raw.member((0, 0, 0, 0, 1 << built['auxiliary_record'], 0)) == 'signed'
        paths[key] = {'signed_equal_both_directions': forward and reverse,
                      'projected_rank': len(a.pivots), 'ideal_rank': len(b.pivots),
                      'auxiliary_zero': auxiliary}
    return {'ok': all(p['signed_equal_both_directions'] and p['auxiliary_zero'] for p in paths.values()),
            'paths': paths, 'actual_completeness': actual['completeness'],
            'ideal_completeness': ideal['completeness'],
            'status': 'primitive_only; not a production certificate'}


def enumerate_primitives(dom, level, *, include_rho=False):
    """D4a radius-two (L-infinity); D4b entire reservation, weights <=4/6.

    Optional rho sites are candidate ancillas only, never strip data. They
    still require explicit layer-occupancy/reset verification on realization.
    """
    if level not in ('D4a', 'D4b') or dom.get('status') != 'ok':
        raise ValueError('valid domain and D4 level required')
    free = set(dom['strip'])
    ancillas = free | (set(dom['prod']) if include_rho else set())
    allowed = free | set(dom['pdata']) | set(dom['ndata'])
    weight = 4 if level == 'D4a' else 6
    result = []
    for ab in sorted(q for q in ancillas if int(2*q[0]) % 2):
        for aa in sorted(q for q in fs._diag(ab) if q in ancillas):
            if level == 'D4a' and any(min((max(abs(q[0]-g[0]), abs(q[1]-g[1])) for g in dom['graft_data']),
                                        default=float('inf')) > 2 for q in (aa, ab)):
                continue
            sa = sorted((set(fs._diag(ab)) & allowed) - {aa})
            sb = sorted((set(fs._diag(aa)) & allowed) - {ab})
            for na in range(1, len(sa)+1):
                for nb in range(1, min(len(sb), weight-na)+1):
                    for a, b in itertools.product(itertools.combinations(sa, na), itertools.combinations(sb, nb)):
                        p = Primitive(ab, aa, a, b)
                        if p.support & free:
                            p.validate(strip=free, region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                                       live_data=set(dom['pdata']) | set(dom['ndata']))
                            result.append(p)
    return result


def augmented_domain(dom, level, *, include_rho=False):
    primitives = enumerate_primitives(dom, level, include_rho=include_rho)
    zc = list(dom['zc']) + [ci.Tile(ci.pauli((q, 'Z') for q in p.support), p.a_a) for p in primitives]
    roles = [(fs._k(t.measure),) for t in dom['zc']] + [tuple(sorted(p.ancillas)) for p in primitives]
    return dict(dom, level=level, zc=zc, d4_primitives=primitives, centres_of=roles,
                d4_start=len(dom['zc']), include_rho=include_rho,
                coverage=('D1-D3 plus D4 free/rho pairs; rho layer verification pending' if include_rho else
                          'D1-D3 plus D4 free-pair subset; rho pairs not enumerated'))


class Algebra(fs._Alg):
    """Both centres consume capacity and cannot be used as strip data."""

    def role_violations(self, sel):
        loads, data = {}, set()
        for j in sel:
            for q in self.dom['centres_of'][j]:
                loads[q] = loads.get(q, 0)+1
            data.update(self.strip_of[j])
        return [(q, 'capacity') for q, n in sorted(loads.items()) if n > self.capacity] + [
            (q, 'ancilla_and_strip') for q in sorted(set(loads) & data)]

    def roles_ok(self, sel):
        return not self.role_violations(sel)


def milp_selection(alg, cuts=(), nogoods=(), *, time_limit=60):
    """R-a MILP with BOTH ancilla roles and independently checked results."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    J, K = len(alg.a), len(alg.u)
    ns, npn = len(alg.strip), len(alg.pn)
    Q = ns+npn
    centres = alg.dom['centres_of']
    sites = sorted(set(alg.strip) | {q for row in centres for q in row})
    index = {q: i for i, q in enumerate(sites)}
    R = len(sites)
    s0, a0, nv = 2*J+K+Q, 2*J+K+Q+R, 2*J+K+Q+2*R
    eq = lil_matrix((Q, nv))
    rhs, degree = np.zeros(Q), np.zeros(Q)
    for j, (a, b) in enumerate(zip(alg.a, alg.b)):
        v = a | (b << ns)
        for i in range(Q):
            if v >> i & 1:
                eq[i, J+j] = 1
                degree[i] += 1
    for k, v in enumerate(alg.u):
        for i in range(npn):
            if v >> i & 1:
                eq[ns+i, 2*J+k] = 1
                degree[ns+i] += 1
    for i in range(Q):
        eq[i, 2*J+K+i] = -2
        if i >= ns:
            rhs[i] = alg.t >> (i-ns) & 1
    rows, lower, upper = [], [], []
    def add(row, lo=-np.inf, hi=0):
        rows.append(row)
        lower.append(lo)
        upper.append(hi)
    for j in range(J):
        add({J+j: 1, j: -1})
        for q in centres[j]:
            add({j: 1, a0+index[q]: -1})
        for q in alg.strip_of[j]:
            add({j: 1, s0+index[q]: -1})
    for q, i in index.items():
        add({s0+i: 1, a0+i: 1}, hi=1)
        uses = {j: 1 for j in range(J) if q in centres[j]}
        if uses:
            add(uses, hi=alg.capacity)
    for cut in cuts:
        add({j: 1 for j in cut}, hi=len(cut)-1)
    for excluded in nogoods:
        ss = set(excluded)
        add({j: -1 if j in ss else 1 for j in range(J)}, lo=1-len(ss), hi=np.inf)
    inequality = lil_matrix((len(rows), nv))
    for i, row in enumerate(rows):
        for j, v in row.items():
            inequality[i, j] = v
    ub = np.concatenate([np.ones(2*J+K), np.maximum(degree//2+1, 1), np.ones(2*R)])
    cost = np.concatenate([np.ones(J), np.zeros(nv-J)])
    result = milp(cost, integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub),
                  constraints=[LinearConstraint(eq.tocsr(), rhs, rhs),
                               LinearConstraint(inequality.tocsr(), lower, upper)],
                  options={'time_limit': time_limit, 'disp': False})
    info = {'status': int(result.status), 'message': str(result.message),
            'optimal': result.status == 0, 'objective': result.fun,
            'dual_bound': getattr(result, 'mip_dual_bound', None), 'gap': getattr(result, 'mip_gap', None)}
    if result.x is None:
        return None, info
    selected = [j for j in range(J) if result.x[j] > 0.5]
    if not alg.roles_ok(selected) or not alg.r_a(selected) or any(set(cut) <= set(selected) for cut in cuts):
        raise ValueError('MILP candidate fails exact role/R-a/cut verification')
    if any(set(selected) == set(x) for x in nogoods):
        raise ValueError('MILP repeats an excluded candidate')
    return selected, info


def search_algebra(dom, *, unit=50, time_limit=60, checkpoint=None):
    """One resumable CEGAR unit; never labels an algebra result physical."""
    from cultiv._outer import _four_d4_algebra
    alg = Algebra(dom)
    identity = {
        'domain': fs.domain_digest(dom),
        'centres': dom['centres_of'],
        'module': SOURCE_SHA256,
        'algebra_module': _four_d4_algebra.SOURCE_SHA256,
        'inputs': [ci.code_json(dom['pw']), ci.code_json(dom['nw'])],
        'strip': dom['strip'],
        'time_limit': time_limit,
    }
    key = ci._sha(json.dumps(identity, sort_keys=True))
    state = {'key': key, 'cuts': [], 'iterations': 0, 'history': [], 'status': 'searching'}
    path = Path(checkpoint) if checkpoint is not None else None
    if path is not None and path.exists():
        state = json.loads(path.read_text())
        if state['key'] != key:
            raise ValueError('checkpoint domain, roles, code or solver settings changed')
    def persist():
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, indent=2, default=str)+'\n')
            tmp.replace(path)
    if state['status'] == 'algebraic_candidate':
        return state
    witness = alg.r_a_dual_witness()
    if witness:
        state.update(status='finite_R_a_obstruction', witness=witness)
        persist()
        return state
    for _ in range(unit):
        selected, info = milp_selection(alg, state['cuts'], time_limit=time_limit)
        state['iterations'] += 1
        row = {'iteration': state['iterations'], 'solver': info, 'selected': selected}
        state['history'].append(row)
        if selected is None:
            state.update(status='unresolved', reason='MILP returned no incumbent; not an impossibility certificate')
            persist()
            return state
        bad = alg.r_b_bad(selected)
        row['R_b_counterexamples'] = bad
        if bad:
            state['cuts'].extend(cut for cut in bad if cut not in state['cuts'])
            persist()
            continue
        znew = [dom['zc'][j] for j in selected]
        strip = fs.used_strip(dom, znew)
        direct = _four_d4_algebra.tcms_algebra(dom['pw'], dom['nw'], strip, znew)
        if not direct.get('direct_decision') or not direct.get('l1_agrees'):
            raise ValueError('exact R-a/R-b disagrees with independent merged-code decision')
        state.update(status='algebraic_candidate', selected=selected,
                     two_centre_selected=[j for j in selected if j >= dom['d4_start']],
                     algebra={k: direct[k] for k in ('r_a', 'r_b', 'k', 'noncommuting_pairs', 'in_span',
                                                    'lost_x_stabilisers', 'deformed', 'flux_nonlocal', 'l1_agrees')},
                     physical_acceptance=False)
        persist()
        return state
    state.update(status='unresolved', reason='CEGAR unit exhausted')
    persist()
    return state
