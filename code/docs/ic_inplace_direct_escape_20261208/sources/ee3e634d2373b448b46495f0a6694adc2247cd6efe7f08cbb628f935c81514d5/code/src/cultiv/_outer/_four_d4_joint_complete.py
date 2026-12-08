"""Exact local-completion accelerator for the unchanged D4 joint search.

Candidate acceptance, distance cuts and the finite physical domain remain
identical. Only concrete fixed-Z X-completion precedes the subset-span test.
"""

import hashlib
import json
from pathlib import Path

from cultiv._outer import _four_d4_joint as joint
from cultiv._outer._four_d4_joint import ci, d4, algebra, distance, local, sat, fs

SOURCE_SHA256 = joint.SOURCE_SHA256
COMPLETION_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class CompletionModel(joint.JointModel):
    def solve(self, *, timeout_seconds=60, iterations=50, checkpoint=None, minimum_distance=None):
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
            # Local X projection preserves all input X stabilizers, while the
            # complementary logical X_P X_N must also remain deformable.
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
