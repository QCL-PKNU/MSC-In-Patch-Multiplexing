"""Diagnosis-only joint X/Z search with declared three-ancilla X primitives.

Original D4 sources remain untouched. This constructor adds three physical
ancilla roles to the original joint constraints; exact group/split/distance
judgment is retained through the separately checked three-ancilla local judge.
The chosen finite primitive subset is stored in every diagnostic checkpoint.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path
from cultiv._outer import _four_d4_joint as joint
from cultiv._outer._four_d4_joint import ci, d4, algebra, distance, sat, fs
from cultiv._outer import _four_three_ancilla_local as local
from cultiv._outer._four_d4_joint_grouped import GroupedCompletionModel

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
COMPLETION_SOURCE_SHA256 = SOURCE_SHA256


class ThreeCompletionModel(joint.JointModel):
    _closure_groups = GroupedCompletionModel._closure_groups
    add_full_span_witness = GroupedCompletionModel.add_full_span_witness

    def __init__(self, dom, *, require_strip_x_coverage=False, precheck_z_pairs=False, backend='smt',
                 regular_half_strip_radius=None, regular_z_band=False):
        if dom.get('three_ancilla_diagnostic') is not True or dom['capacity'] not in (2,3,4):
            raise ValueError('approved three-ancilla diagnosis domain required')
        for p in dom['three_primitives']:
            p.validate(strip=dom['strip'],region=set(dom['region']) | set(dom['pdata']) | set(dom['ndata']),
                       live_data=set(dom['pdata']) | set(dom['ndata']))
        self.dom = dom
        self.alg = alg = d4.Algebra(dom)
        # Extra Z checks can remove flux modes and enable a local generating
        # set. Selection must therefore be independent of the R-a witness.
        self.boolean = boolean = sat.BooleanModel(alg, coefficient_selection=False, backend=backend)
        z3, ctx, solver = boolean.z3, boolean.context, boolean.solver
        self.z_columns = [0] * (len(alg.strip)+len(alg.pn))
        for j, (a, pn) in enumerate(zip(alg.a, alg.b)):
            for i in ci._bits(a | (pn << len(alg.strip))):
                self.z_columns[i] |= 1 << j
        self.strip_users = [ci._bits(v) for v in self.z_columns[:len(alg.strip)]]
        self.old_x = old_x = [t for c in (dom['pw'], dom['nw']) for t in c.tiles if t.basis == 'X']
        pmask = lambda t: sum(1 << alg.pidx[fs._k(q)] for q, _ in t.pauli if fs._k(q) in alg.pidx)
        self.old_vectors = old_vectors = [pmask(t) for t in old_x]
        self.logical_x_witness = (sum(1 << alg.pidx[q] for q, _ in dom['pw'].logical_x)
                                  ^ sum(1 << alg.pidx[q] for q, _ in dom['nw'].logical_x))
        boolean.add_witness(self.logical_x_witness)
        self.logical_strip = boolean.deformations[self.logical_x_witness]
        old_piv, _ = fs._elim_combos(old_vectors)
        self.xrows = xrows = []
        seen = set()
        def add(tile, centres, kind, primitive=None):
            key = (tile.pauli, tuple(sorted(centres)))
            if key in seen:
                return
            p = pmask(tile)
            if fs._reduce(old_piv, p)[0]:
                return
            strip = {fs._k(q) for q, _ in tile.pauli if fs._k(q) in alg.sidx}
            if set(centres) & (strip | set(alg.pn)):
                return
            seen.add(key)
            xrows.append({'tile': tile, 'centres': key[1], 'pn': p,
                          'strip': sum(1 << alg.sidx[q] for q in strip), 'kind': kind, 'primitive': primitive})
        for tile in old_x:
            add(tile, () if tile.measure is None else (fs._k(tile.measure),), 'unchanged')
            if tile.measure is not None:
                centre = fs._k(tile.measure)
                neighbours = sorted(set(fs._diag(centre)) & set(alg.strip))
                for bits in itertools.product((False, True), repeat=len(neighbours)):
                    extra = [(q, 'X') for q, take in zip(neighbours, bits) if take]
                    if extra:
                        add(ci.Tile(ci.pauli(list(tile.pauli)+extra), tile.measure), (centre,), 'deformed_native')
        for tile in dom['xc']:
            add(tile, (fs._k(tile.measure),), 'single')
        for primitive in dom['d4_primitives']:
            add(ci.Tile(ci.pauli((q, 'X') for q in primitive.support), primitive.a_a),
                primitive.ancillas, 'D4')
        for primitive in dom['three_primitives']:
            add(ci.Tile(ci.pauli((q, 'X') for q in primitive.support), primitive.measure),
                primitive.ancillas, 'three_ancilla_diagnostic', primitive)
        self.xselected = xs = [z3.Bool(f'physical_x{i}', ctx) for i in range(len(xrows))]
        zusers, xusers = {}, {}
        for j, centres in enumerate(dom['centres_of']):
            for q in centres:
                zusers.setdefault(q, []).append(boolean.selected[j])
        for i, row in enumerate(xrows):
            for q in row['centres']:
                xusers.setdefault(q, []).append(xs[i])
                if q in boolean.ancilla_role:
                    solver.add(z3.Implies(xs[i], boolean.ancilla_role[q]))
            for col in ci._bits(row['strip']):
                q = alg.strip[col]
                solver.add(z3.Implies(xs[i], boolean.strip_role[q]))
                users = [boolean.selected[j] for j in self.strip_users[col]]
                active = z3.Or(*users) if users else z3.BoolVal(False, ctx)
                solver.add(z3.Implies(xs[i], active))
            conflicts = [boolean.selected[j] for j in self.z_overlap_indices(
                row['strip'] | (row['pn'] << len(alg.strip)))]
            if conflicts:
                solver.add(z3.Implies(xs[i], z3.Not(z3.Or(*conflicts))))
            if row['kind'] == 'unchanged':
                solver.add(z3.Or(xs[i], *conflicts))  # K must be kept.
        fixed_load = {}
        for code in (dom['pw'], dom['nw']):
            for tile in code.tiles:
                if tile.basis == 'Z' and tile.measure is not None:
                    q = fs._k(tile.measure)
                    fixed_load[q] = fixed_load.get(q, 0)+1
        for q in set(zusers) | set(xusers):
            limit = dom['capacity'] if q in set(dom['anc']) else 1
            users = zusers.get(q, [])+xusers.get(q, [])
            solver.add(z3.PbLe([(v, 1) for v in users], limit-fixed_load.get(q, 0)))
        self.projection_witnesses = []
        self.full_span_witnesses = []
        self.distance_witnesses = []
        self.require_strip_x_coverage = require_strip_x_coverage
        self.regular_half_strip_radius = regular_half_strip_radius
        self.forced_regular_z = []
        if regular_half_strip_radius is not None:
            if type(regular_half_strip_radius) is not int or regular_half_strip_radius < 0 or not dom.get('graft_data'):
                raise ValueError('regular-strip restriction needs a graft and a nonnegative integer radius')
            for q in alg.strip:
                near = min(max(abs(q[0]-g[0]), abs(q[1]-g[1])) for g in dom['graft_data']) <= regular_half_strip_radius
                if int(2*q[0]) % 2 and not near:
                    solver.add(z3.Not(boolean.strip_role[q]))
        if regular_z_band:
            if regular_half_strip_radius is None:
                raise ValueError('regular Z-band restriction requires an explicit graft radius')
            phases = {(math.floor(t.measure[0])+math.floor(t.measure[1])) % 2
                      for t in dom['nw'].tiles if t.basis == 'Z' and len(t.pauli) == 4}
            if len(phases) != 1:
                raise ValueError('neighbour has no unique regular Z checkerboard phase')
            phase = next(iter(phases))
            for j, tile in enumerate(dom['zc'][:dom['d4_start']]):
                q = fs._k(tile.measure)
                near = min(max(abs(q[0]-g[0]), abs(q[1]-g[1])) for g in dom['graft_data']) <= regular_half_strip_radius
                if (len(tile.pauli) == 4 and int(2*q[0]) % 2
                        and (math.floor(q[0])+math.floor(q[1])) % 2 == phase and not near):
                    solver.add(boolean.selected[j])
                    self.forced_regular_z.append(j)
        if require_strip_x_coverage:
            # Optional search restriction, never an impossibility oracle:
            # omit Z-fixed isolated strip qubits and demand X coverage.
            for col, users in enumerate(self.strip_users):
                if not users:
                    continue
                active = z3.Or(*[boolean.selected[j] for j in users])
                hits = [xs[i] for i, row in enumerate(xrows) if row['strip'] >> col & 1]
                covered = z3.Or(*hits) if hits else z3.BoolVal(False, ctx)
                solver.add(z3.Implies(active, covered))
        self.z_pair_precheck_count = 0
        if precheck_z_pairs:
            # With strip X coverage, an undetected two-qubit Z error touching
            # strip must lie in some candidate X support: the two nonzero
            # syndromes must coincide. Add the necessary distance condition
            # for all such pairs, including supports not yet seen as faults.
            ns = len(alg.strip)
            pairs = set()
            for row in xrows:
                for i, j in itertools.combinations(ci._bits(row['strip'] | (row['pn'] << ns)), 2):
                    if i < ns:
                        pairs.add((i, j))
            coordinates = alg.strip+alg.pn
            for i, j in sorted(pairs):
                self.add_distance_witness('Z', [coordinates[i], coordinates[j]], record=False)
            self.z_pair_precheck_count = len(pairs)

    def solve(self, *, timeout_seconds=60, iterations=50, checkpoint=None, minimum_distance=None):
        if minimum_distance != 15:
            raise ValueError('approved minimum distance is 15')
        if self.z_pair_precheck_count and (minimum_distance is None or minimum_distance < 3):
            raise ValueError('pair precheck requires requested distance at least 3')
        boolean, alg = self.boolean, self.alg
        state = {'status': 'searching', 'history': [], 'domain_digest': fs.domain_digest(self.dom),
                 'n_x_candidates': len(self.xrows), 'physical_acceptance': False,
                 'Z_selection_independent_of_R_a_coefficients': True,
                 'source_sha256': {Path(m.__file__).name: m.SOURCE_SHA256
                                   for m in (d4, algebra, distance, local, sat)},
                 'joint_source_sha256': SOURCE_SHA256, 'source_binding': 'module_import',
                 'x_domain_digest': ci._sha(json.dumps([[ci.pj(r['tile'].pauli), r['centres']] for r in self.xrows])),
                 'inputs_digest': ci._sha(json.dumps([ci.code_json(self.dom['pw']), ci.code_json(self.dom['nw'])])),
                 'scope': 'diagnostic finite-domain synthesis; no formal UNSAT certificate or physical acceptance'}
        state['minimum_distance'] = minimum_distance
        state['three_ancilla_diagnostic'] = True
        state['adoption_authorized'] = False
        state['declared_three_primitives'] = [{'path':p.path,'supports':p.supports} for p in self.dom['three_primitives']]
        state['require_strip_x_coverage'] = self.require_strip_x_coverage
        state['z_pair_precheck_count'] = self.z_pair_precheck_count
        state['solver_backend'] = boolean.backend
        state['regular_half_strip_radius'] = self.regular_half_strip_radius
        state['forced_regular_z'] = self.forced_regular_z
        def persist():
            state['projection_witnesses'] = self.projection_witnesses
            state['R_b_witnesses'] = boolean.witnesses
            state['full_span_witnesses'] = self.full_span_witnesses
            state['distance_witnesses'] = self.distance_witnesses
            if checkpoint:
                path = Path(checkpoint)
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(state, indent=2)+'\n')
                temporary.replace(path)
        persist()
        for _ in range(iterations):
            selected, info = boolean.solve(timeout_seconds)
            state['history'].append({'solver': info, 'selected': selected,
                                     'projection_constraints': len(self.projection_witnesses)})
            if selected is None:
                state['status'] = 'solver_unsat_unverified' if info['status'] == 'unsat' else 'unresolved'
                persist()
                return state
            model = boolean.solver.model()
            chosen_x = [i for i, v in enumerate(self.xselected) if boolean.z3.is_true(model.eval(v, model_completion=True))]
            # Reject loss of input checks before iterating arbitrary physical-X
            # subsets. The complementary logical pair also remains deformable.
            bad = alg.r_b_bad(selected)
            if bad:
                full_basis = ci.gf2_nullspace(alg.u+[alg.t], len(alg.pn))
                for item in bad:
                    # r_b_bad returns check-combination index sets, not PN rows.
                    v = 0
                    for j in item:
                        v ^= alg.b[j]
                    if any((v & w).bit_count() % 2 for w in boolean.witnesses):
                        continue
                    boolean.add_witness(next(w for w in full_basis if (v & w).bit_count() % 2))
                persist()
                continue
            rows = [self.dom['zc'][j] for j in selected]
            ar = algebra.tcms_algebra(self.dom['pw'], self.dom['nw'], fs.used_strip(self.dom, rows), rows)
            assert ar['direct_decision'] and ar['l1_agrees']
            # Complete the fixed-Z candidate against ALL compatible local
            # X rows before generating a cut from one arbitrary SAT subset.
            completion = local.localise(self.dom, selected, timeout_seconds=30, iterations=100)
            state['completion_source_sha256'] = COMPLETION_SOURCE_SHA256
            state['history'][-1]['complete_local_X'] = {key: completion.get(key) for key in
                ('status', 'dim_x', 'rank_all_local', 'n_candidates', 'missing_x_rank')}
            if completion.get('ok'):
                keys = {(row['tile'].pauli, tuple(row['centres'])) for row in completion['selected_x']}
                keys |= {(tile.pauli, (() if tile.measure is None else (fs._k(tile.measure),)))
                         for tile in completion['fixed_x']}
                chosen_x = [i for i, row in enumerate(self.xrows)
                            if (row['tile'].pauli, tuple(row['centres'])) in keys]
                assert len(chosen_x) == len(keys)
            elif completion['status'] == 'local_span_obstruction':
                obstruction = completion['witness']
                witness = sum(1 << (alg.sidx[tuple(q)] if tuple(q) in alg.sidx else len(alg.strip)+alg.pidx[tuple(q)])
                              for i, q in enumerate(obstruction['coordinates'])
                              if obstruction['annihilator'] >> i & 1)
                self.add_full_span_witness(witness)
                state['history'][-1]['all_local_obstruction_cut'] = witness
                persist()
                continue
            projected = [self.xrows[i]['pn'] for i in chosen_x]
            piv, _ = fs._elim_combos(projected)
            added = 0
            for v in self.old_vectors:
                if fs._reduce(piv, v)[0]:
                    witness = fs.solve_gf2(projected+[v], 1 << len(projected), len(alg.pn))
                    assert witness is not None
                    if witness in self.projection_witnesses:
                        continue
                    eligible = [self.xselected[i] for i, row in enumerate(self.xrows)
                                if (row['pn'] & witness).bit_count() % 2]
                    if not eligible:
                        raise ValueError('original X candidates missing from joint domain')
                    boolean.solver.add(boolean.z3.Or(*eligible))
                    self.projection_witnesses.append(witness)
                    added += 1
            state['history'][-1].update(n_selected_x=len(chosen_x), new_projection_constraints=added)
            if added:
                persist()
                continue
            ns = len(alg.strip)
            full_selected = [self.xrows[i]['strip'] | (self.xrows[i]['pn'] << ns) for i in chosen_x]
            full_piv, _ = fs._elim_combos(full_selected)
            new_witnesses = []
            for tile in ar['code'].tiles:
                if tile.basis != 'X':
                    continue
                v = sum(1 << (alg.sidx[q] if q in alg.sidx else ns+alg.pidx[q]) for q, _ in tile.pauli)
                if fs._reduce(full_piv, v)[0]:
                    w = fs.solve_gf2(full_selected+[v], 1 << len(full_selected), ns+len(alg.pn))
                    assert w is not None and (w & v).bit_count() % 2
                    if w not in new_witnesses:
                        new_witnesses.append(w)
            if new_witnesses:
                for w in new_witnesses:
                    self.add_full_span_witness(w)
                state['history'][-1]['new_full_span_constraints'] = len(new_witnesses)
                persist()
                continue
            report = local.certify_selected(self.dom, selected, [self.xrows[i] for i in chosen_x], ar)
            state['locality'] = {k: v for k, v in report.items()
                                 if k not in ('code', 'selected_x', 'fixed_x', 'algebra')}
            state['selected'] = selected
            state['status'] = 'local_candidate' if report['ok'] else 'algebraic_candidate_locality_failed'
            if report['ok']:
                state['code'] = ci.code_json(report['code'])
                state['selected_three_primitives'] = [{'path':r['primitive'].path,'supports':r['primitive'].supports}
                    for r in report['selected_x'] if r['kind']=='three_ancilla_diagnostic']
                state['selected_x'] = [{'pauli': ci.pj(c['tile'].pauli), 'centres': c['centres'], 'kind': c['kind']}
                                       for c in report['selected_x']]
                if minimum_distance is not None:
                    from cultiv._outer import _four_geometry as fg
                    distances = ci.code_distances(report['code'], brute=False, stim_cross=False)
                    rejected = False
                    # Cheap exact graphlike Z witnesses first; do not spend a
                    # long X minimization on a candidate already known to fail.
                    for basis in ('Z', 'X'):
                        row = distances[basis]
                        if row['status'] != 'exact':
                            split = fg.split_distance(report['code'], basis, max_hyper=8, max_defects=16)
                            if split['status'] == 'exact' and split['value'] >= minimum_distance:
                                row = distances[basis] = split
                            else:
                                # The frozen split oracle verifies its witness
                                # internally but does not export its support.
                                # Obtain an explicit independently rechecked
                                # MILP witness before creating any rejection cut.
                                row = distances[basis] = dict(fg.milp_distance(report['code'], basis, time_limit=30),
                                                               split=split)
                        upper = row.get('upper_bound', row.get('value'))
                        if upper is not None and upper < minimum_distance:
                            support = [ci.qk(q) for q in row['witness']]
                            assert ci.verify_logical_witness(report['code'], basis, support)['ok']
                            self.add_distance_witness(basis, support)
                            state['history'][-1]['distance_rejected'] = self.distance_witnesses[-1]
                            batch = distance.short_errors(report['code'], basis, minimum_distance)
                            if len(batch) < 128:
                                batch += distance.nearby_errors(report['code'], basis, support, minimum_distance,
                                                                limit=128-len(batch))
                            existing = {(e['basis'], tuple(sorted(map(ci.qk, e['support']))))
                                        for e in self.distance_witnesses}
                            added_errors = 0
                            for error in batch:
                                key = (basis, tuple(sorted(error)))
                                if key not in existing:
                                    self.add_distance_witness(basis, error)
                                    existing.add(key)
                                    added_errors += 1
                            state['history'][-1]['additional_distance_witnesses'] = added_errors
                            rejected = True
                            break
                    state['distances'] = distances
                    if rejected:
                        state['status'] = 'searching'
                        persist()
                        continue
                    state['status'] = ('static_distance_candidate' if all(
                        r['status'] == 'exact' and r['value'] >= minimum_distance for r in distances.values())
                        else 'local_candidate_distance_unresolved')
            persist()
            return state
        state['status'] = 'unresolved'
        persist()
        return state
