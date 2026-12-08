"""Z-first synthesis with an overapproximation of physical X availability.

Each available X row is individually feasible for the selected Z roles and
loads. Joint X capacity is deferred to the unchanged exact local completion
and final certificate. This can admit extra search states, never extra
accepted codes. An unresolved local completion is not an impossibility proof.
"""
import itertools
import json
from pathlib import Path
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel
from cultiv._outer._four_d4_joint import ci, d4, sat, fs


class RelaxedThreeModel(ThreeCompletionModel):
    def __init__(self, dom, *, backend='finite_domain'):
        if dom.get('three_ancilla_diagnostic') is not True or dom['capacity'] not in (2,3,4):
            raise ValueError('approved diagnostic domain required')
        for p in dom['three_primitives']:
            p.validate(strip=dom['strip'],region=set(dom['region'])|set(dom['pdata'])|set(dom['ndata']),
                       live_data=set(dom['pdata'])|set(dom['ndata']))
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
        fixed_load = {}
        for code in (dom['pw'],dom['nw']):
            for tile in code.tiles:
                if tile.basis == 'Z' and tile.measure is not None:
                    q = fs._k(tile.measure)
                    fixed_load[q] = fixed_load.get(q,0)+1
        zusers = {}
        for j,centres in enumerate(dom['centres_of']):
            for q in centres: zusers.setdefault(q,[]).append(boolean.selected[j])
        active = [z3.Or(*[boolean.selected[j] for j in js]) if js else z3.BoolVal(False,ctx)
                  for js in self.strip_users]
        # These subexpressions depend only on a Z row or centre, never on
        # which X row reuses them. Construct each once instead of rebuilding
        # identical ASTs for every path/support assignment.
        not_selected = [z3.Not(v) for v in boolean.selected]
        declared_ancillas = set(dom['anc'])
        centre_terms = {}
        for q in {q for row in xrows for q in row['centres']}:
            terms = []
            if q in alg.sidx:
                terms.append(z3.Not(active[alg.sidx[q]]))
            limit = (dom['capacity'] if q in declared_ancillas else 1)-fixed_load.get(q,0)-1
            if limit < 0:
                terms.append(z3.BoolVal(False,ctx))
            elif zusers.get(q):
                terms.append(z3.PbLe([(v,1) for v in zusers[q]],limit))
            centre_terms[q] = terms
        self.xselected = []
        for row in xrows:
            terms = [active[i] for i in ci._bits(row['strip'])]
            terms += [not_selected[j] for j in self.z_overlap_indices(
                row['strip'] | (row['pn'] << len(alg.strip)))]
            for q in row['centres']:
                terms.extend(centre_terms[q])
            self.xselected.append(z3.And(*terms) if terms else z3.BoolVal(True,ctx))
        self.projection_witnesses = []
        self.full_span_witnesses = []
        self.distance_witnesses = []
        self.require_strip_x_coverage = False
        self.regular_half_strip_radius = None
        self.forced_regular_z = []
        self.z_pair_precheck_count = 0

    def solve(self, **kwargs):
        result = super().solve(**kwargs)
        result['search_relaxation'] = {
            'joint_X_capacity_deferred':True,
            'final_exact_local_group_roles_capacity_distance_unchanged':True,
            'physical_acceptance':False}
        if kwargs.get('checkpoint'):
            path = Path(kwargs['checkpoint'])
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result,indent=2)+'\n')
            temporary.replace(path)
        return result
