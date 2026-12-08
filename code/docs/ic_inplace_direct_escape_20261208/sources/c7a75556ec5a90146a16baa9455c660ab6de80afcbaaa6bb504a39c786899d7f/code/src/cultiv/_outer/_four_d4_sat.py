"""Independent Boolean D4 synthesis; optional solver isolated in .collab/tools.

The SAT model eliminates the U coefficients in R-a over GF(2), then uses
Boolean XOR, role and capacity constraints. Every SAT incumbent is checked by
the original algebra implementation and the independent merged-code builder.
An unverified solver UNSAT response is not a research impossibility verdict.
"""

import functools
import hashlib
import importlib
import json
from pathlib import Path
import sys

from cultiv._construction import _common_interface as ci
from cultiv._outer import _four_d4 as d4
from cultiv._outer import _four_d4_algebra as d4_algebra
from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def solver_module():
    vendor = Path(__file__).resolve().parents[4] / '.collab/tools/d4_z3'
    if not (vendor / 'z3/__init__.py').exists():
        raise RuntimeError('isolated z3-solver==4.12.2.0 is not installed in .collab/tools/d4_z3')
    sys.path.insert(0, str(vendor))
    try:
        z3 = importlib.import_module('z3')
    finally:
        sys.path.remove(str(vendor))
    if Path(z3.__file__).resolve().parent != vendor / 'z3' or z3.get_version() != (4, 12, 2, 0):
        raise RuntimeError('unexpected solver location/version')
    return z3


def quotient(pivots, vector):
    """Linear quotient normal form, including pivots BELOW unmatched bits.

    fs._reduce is a membership test that stops at its first unmatched bit;
    that remainder is not a linear quotient map.
    """
    for bit in sorted(pivots, reverse=True):
        if vector >> bit & 1:
            vector ^= pivots[bit][0]
    return vector


class BooleanModel:
    def __init__(self, alg, *, coefficient_selection=True, backend='smt'):
        self.alg = alg
        self.z3 = z3 = solver_module()
        self.context = ctx = z3.Context()
        if backend not in ('smt', 'finite_domain'):
            raise ValueError('unknown Boolean solver backend')
        self.backend = backend
        self.solver = z3.Solver(ctx=ctx) if backend == 'smt' else z3.SolverFor('QF_FD', ctx=ctx)
        self.selected = selected = [z3.Bool(f'z{j}', ctx) for j in range(len(alg.a))]
        self.coefficients = coefficients = (selected if coefficient_selection else
            [z3.Bool(f'ra{j}', ctx) for j in range(len(alg.a))])
        if not coefficient_selection:
            for coefficient, used in zip(coefficients, selected):
                self.solver.add(z3.Implies(coefficient, used))
        sites = sorted(set(alg.strip) | {q for row in alg.dom['centres_of'] for q in row})
        self.strip_role = strip_role = {q: z3.Bool(f's{i}', ctx) for i, q in enumerate(sites)}
        self.ancilla_role = ancilla_role = {q: z3.Bool(f'a{i}', ctx) for i, q in enumerate(sites)}
        for q in sites:
            self.solver.add(z3.Not(z3.And(strip_role[q], ancilla_role[q])))
            users = [selected[j] for j, centres in enumerate(alg.dom['centres_of']) if q in centres]
            if users:
                self.solver.add(z3.PbLe([(v, 1) for v in users], alg.capacity))
        for j, z in enumerate(selected):
            for q in alg.dom['centres_of'][j]:
                self.solver.add(z3.Implies(z, ancilla_role[q]))
            for q in alg.strip_of[j]:
                self.solver.add(z3.Implies(z, strip_role[q]))
        ns = len(alg.strip)
        reduced = [a | (quotient(alg.piv_u, b) << ns) for a, b in zip(alg.a, alg.b)]
        target = quotient(alg.piv_u, alg.t) << ns
        for i in range(ns+len(alg.pn)):
            terms = [coefficients[j] for j, v in enumerate(reduced) if v >> i & 1]
            rhs = bool(target >> i & 1)
            if terms or rhs:
                self.solver.add(self.xor(terms) == rhs)
        self.witnesses = []
        self.deformations = {}

    def xor(self, terms):
        return functools.reduce(self.z3.Xor, terms, self.z3.BoolVal(False, self.context))

    def add_witness(self, witness):
        alg, z3 = self.alg, self.z3
        if witness in self.witnesses or any((witness & u).bit_count() % 2 for u in alg.u+[alg.t]):
            raise ValueError('duplicate or invalid R-b witness')
        k = len(self.witnesses)
        x = [z3.Bool(f'x{k}_{i}', self.context) for i in range(len(alg.strip))]
        for q, v in zip(alg.strip, x):
            self.solver.add(z3.Implies(v, self.strip_role[q]))
        parity = {a: self.xor([x[i] for i in range(len(x)) if a >> i & 1]) for a in set(alg.a)}
        for j, a in enumerate(alg.a):
            self.solver.add(z3.Implies(self.selected[j], parity[a] == bool((alg.b[j] & witness).bit_count() % 2)))
        self.witnesses.append(witness)
        self.deformations[witness] = x

    def solve(self, timeout_seconds=60):
        self.solver.set(timeout=int(timeout_seconds*1000))
        result = self.solver.check()
        info = {'status': str(result), 'version': self.z3.get_version_string(), 'backend': self.backend,
                'R_b_witnesses': len(self.witnesses), 'timeout_seconds': timeout_seconds}
        if result != self.z3.sat:
            info['reason'] = self.solver.reason_unknown() if result == self.z3.unknown else 'unverified solver UNSAT'
            return None, info
        model = self.solver.model()
        selected = [i for i, z in enumerate(self.selected) if self.z3.is_true(model.eval(z, model_completion=True))]
        alg = self.alg
        if not alg.roles_ok(selected) or not alg.r_a(selected):
            raise ValueError('SAT incumbent fails original exact R-a/role checks')
        for w in self.witnesses:
            rhs = sum(((alg.b[j] & w).bit_count() % 2) << i for i, j in enumerate(selected))
            if fs.solve_gf2([alg.a[j] for j in selected], rhs, len(alg.strip)) is None:
                raise ValueError('SAT incumbent fails exact R-b deformation equation')
        return selected, info


def search(dom, *, iterations=50, timeout_seconds=60, checkpoint=None):
    alg = d4.Algebra(dom)
    boolean = BooleanModel(alg)
    mask = lambda pauli: sum(1 << alg.pidx[fs._k(q)] for q, _ in pauli)
    basis = [mask(t.pauli) for code in (dom['pw'], dom['nw']) for t in code.tiles if t.basis == 'X']
    basis.append(mask(dom['pw'].logical_x) ^ mask(dom['nw'].logical_x))
    if ci.gf2_rank(basis) != len(alg.pn)-ci.gf2_rank(alg.u+[alg.t]) or any(
            (w & u).bit_count() % 2 for w in basis for u in alg.u+[alg.t]):
        raise ValueError('incomplete physical R-b annihilator basis')
    basis = sorted(set(basis), key=lambda w: (w.bit_count(), w))
    key = ci._sha(json.dumps({'domain': fs.domain_digest(dom), 'roles': dom['centres_of'],
                              'pn_codes': [ci.code_json(dom['pw']), ci.code_json(dom['nw'])],
                              'strip': dom['strip'],
                              'source': SOURCE_SHA256,
                              'd4_source': d4.SOURCE_SHA256,
                              'algebra_source': d4_algebra.SOURCE_SHA256,
                              'solver_version': boolean.z3.get_version_string()}, sort_keys=True))
    state = {'key': key, 'status': 'searching', 'witnesses': [], 'history': [],
             'physical_acceptance': False, 'domain_digest': fs.domain_digest(dom)}
    path = Path(checkpoint) if checkpoint else None
    if path is not None and path.exists():
        state = json.loads(path.read_text())
        if state.get('key') != key:
            raise ValueError('SAT checkpoint does not match source/domain/roles')
        if state['status'] in ('algebraic_candidate', 'solver_unsat_unverified'):
            return state
        for w in state['witnesses']:
            boolean.add_witness(w)
        state['status'] = 'searching'
    def persist():
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, indent=2)+'\n')
            tmp.replace(path)
    for _ in range(iterations):
        persist()
        selected, info = boolean.solve(timeout_seconds)
        state['history'].append({'selected': selected, 'solver': info})
        if selected is None:
            state.update(status='solver_unsat_unverified' if info['status'] == 'unsat' else 'unresolved')
            persist()
            return state
        bad = [v for v, _ in alg.pi(selected) if fs._reduce(alg.piv_ut, v)[0]]
        if not bad:
            # Retain a direct R-a combination. Dropping other checks preserves
            # hereditary R-b and role validity, without claiming minimality.
            ns = len(alg.strip)
            vectors = [alg.a[j] | (alg.b[j] << ns) for j in selected]+[u << ns for u in alg.u]
            pivots, _ = fs._elim_combos(vectors)
            remainder, combination = fs._reduce(pivots, alg.t << ns)
            assert not remainder
            selected = [j for i, j in enumerate(selected) if combination >> i & 1]
            assert alg.roles_ok(selected) and alg.r_a(selected) and not alg.r_b_bad(selected)
            rows = [dom['zc'][j] for j in selected]
            direct = d4_algebra.tcms_algebra(dom['pw'], dom['nw'], fs.used_strip(dom, rows), rows)
            state.update(selected=selected, algebra={k: direct[k] for k in (
                'k', 'r_a', 'r_b', 'in_span', 'l1_agrees', 'noncommuting_pairs',
                'lost_x_stabilisers', 'historical_decision', 'independent_constructions_agree')})
            persist()
            if not direct.get('direct_decision') or not direct.get('l1_agrees'):
                raise ValueError('SAT result fails independent merged-code decision')
            state.update(status='algebraic_candidate')
            persist()
            return state
        if any((v & w).bit_count() % 2 for v in bad for w in boolean.witnesses):
            raise ValueError('SAT incumbent violates an enforced exact witness')
        for v in bad:
            if any((v & w).bit_count() % 2 for w in boolean.witnesses):
                continue
            boolean.add_witness(next(w for w in basis if (v & w).bit_count() % 2))
        state['witnesses'] = list(boolean.witnesses)
        persist()
    state['status'] = 'unresolved'
    persist()
    return state
