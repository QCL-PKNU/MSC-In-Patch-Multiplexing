"""Construct physical-X conditions only when an actual counterexample needs them.

Every expression is identical to the existing relaxed model; concrete final
algebra, capacity, group, split and distance judgments stay independent.
"""
import hashlib
import itertools
import json
from pathlib import Path
from cultiv._outer._four_three_ancilla_joint import ThreeCompletionModel
from cultiv._outer._four_d4_joint import ci, d4, sat, fs
from cultiv._outer import _four_three_ancilla_z as zdomain, _four_three_ancilla_local as local
from cultiv._outer._four_three_ancilla_fixed import verify

SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class LazyAvailability:
    def __init__(self,size,make):
        self.size,self.make,self.cache=size,make,{}

    def __len__(self):
        return self.size

    def __getitem__(self,i):
        if not isinstance(i,int) or not 0<=i<self.size:
            raise IndexError(i)
        if i not in self.cache:
            self.cache[i]=self.make(i)
        return self.cache[i]


class LazyThreeZModel(ThreeCompletionModel):
    def __init__(self, dom, *, backend='finite_domain'):
        zdomain.validate_domain(dom)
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
        def eligibility(i):
            row = xrows[i]
            terms = [active[j] for j in ci._bits(row['strip'])]
            terms += [not_selected[j] for j in self.z_overlap_indices(
                row['strip'] | (row['pn'] << len(alg.strip)))]
            for q in row['centres']:
                terms.extend(centre_terms[q])
            return z3.And(*terms) if terms else z3.BoolVal(True,ctx)
        self.xselected = LazyAvailability(len(xrows),eligibility)
        self.projection_witnesses = []
        self.full_span_witnesses = []
        self.distance_witnesses = []
        self.require_strip_x_coverage = False
        self.regular_half_strip_radius = None
        self.forced_regular_z = []
        self.z_pair_precheck_count = 0

    def solve(self, *, timeout_seconds=45, iterations=16, checkpoint=None, minimum_distance=15):
        if minimum_distance!=15:
            raise ValueError('approved minimum distance is 15')
        zdomain.validate_domain(self.dom)
        b,alg=self.boolean,self.alg
        state={'status':'searching','history':[],'minimum_distance':15,
               'manifest_digest':self.dom['three_z_manifest_digest'],
               'physical_acceptance':False,'adoption_authorized':False,'source_sha256':SOURCE_SHA256,
               'scope':'lazy physical-X conditions with exact concrete final judges',
               'X_candidates':len(self.xrows)}
        def save():
            state['constructed_X_conditions']=len(self.xselected.cache)
            state['R_b_witnesses']=b.witnesses
            state['full_span_witnesses']=self.full_span_witnesses
            state['distance_witnesses']=self.distance_witnesses
            if checkpoint:
                p=Path(checkpoint);tmp=p.with_suffix('.tmp')
                tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
        save()
        full_basis=ci.gf2_nullspace(alg.u+[alg.t],len(alg.pn))
        for step in range(iterations):
            selected,info=b.solve(timeout_seconds)
            row={'selected':selected,'solver':info};state['history'].append(row);save()
            if selected is None:
                state['status']='solver_unsat_unverified' if info['status']=='unsat' else 'unresolved'
                save();return state
            bad=alg.r_b_bad(selected)
            if bad:
                added=[]
                for item in bad:
                    v=0
                    for j in item:v ^= alg.b[j]
                    if any((v&w).bit_count()%2 for w in b.witnesses):continue
                    w=next(w for w in full_basis if (v&w).bit_count()%2)
                    b.add_witness(w);added.append(w)
                assert added
                row['R_b_conditions_added']=added;save();continue
            zdomain.validate_selected(self.dom,selected)
            complete=local.localise(self.dom,selected,timeout_seconds=15,iterations=200)
            row['locality']={k:complete.get(k) for k in ('status','dim_x','rank_all_local','missing_x_rank','iterations')}
            if complete['status']=='local_span_obstruction':
                w=complete['witness']
                vector=sum(1<<(alg.sidx[tuple(q)] if tuple(q) in alg.sidx else len(alg.strip)+alg.pidx[tuple(q)])
                           for i,q in enumerate(w['coordinates']) if w['annihilator']>>i&1)
                if vector in self.full_span_witnesses:
                    # Availability deliberately overapproximates joint X
                    # capacity. A repeated necessary cut may stay satisfied;
                    # exclude only this independently disproved Z assignment.
                    b.solver.add(b.z3.Or(*[b.z3.Not(v) if j in selected else v
                                         for j,v in enumerate(b.selected)]))
                    row['exact_assignment_excluded']='repeated all-local span obstruction'
                else:
                    self.add_full_span_witness(vector)
                    row['full_span_condition_added']=vector
                save();continue
            if not complete.get('ok'):
                state['status']='local_completion_unresolved';save();return state
            checked=verify(self.dom,selected,complete['selected_x'])
            row['fixed_verification']=checked
            row['selected_three_Z']=zdomain.validate_selected(self.dom,selected,circuits=True)
            if checked['status']=='rejected_distance':
                old={(e['basis'],tuple(map(tuple,e['support']))) for e in self.distance_witnesses}
                added=False
                for error in checked['distance_rejected']:
                    support=list(map(tuple,error['support']))
                    if (error['basis'],tuple(support)) not in old:
                        self.add_distance_witness(error['basis'],support);added=True
                if not added:
                    b.solver.add(b.z3.Or(*[b.z3.Not(v) if j in selected else v
                                         for j,v in enumerate(b.selected)]))
                    row['exact_assignment_excluded']='independently rechecked short logical error'
                save();continue
            state.update(status=checked['status'],selected=selected,fixed_verification=checked)
            save();return state
        state['status']='unresolved';save();return state
