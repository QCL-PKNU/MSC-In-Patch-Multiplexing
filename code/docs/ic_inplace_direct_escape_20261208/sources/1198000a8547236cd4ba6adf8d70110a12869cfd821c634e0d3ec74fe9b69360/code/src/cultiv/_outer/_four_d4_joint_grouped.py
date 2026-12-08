"""Equivalent full-span encoding with identical Z columns grouped.

A selected set of identical GF(2) columns generates the same space as one
column available iff any member is selected. Physical selection variables,
roles, capacity, exact algebra, locality and distance acceptance stay intact.
"""
import hashlib
import json
from pathlib import Path
from cultiv._outer._four_d4_joint_complete import CompletionModel

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class GroupedCompletionModel(CompletionModel):
    def _closure_groups(self):
        if hasattr(self, '_grouped_columns'):
            return self._grouped_columns
        groups = {}
        for j, (a, p) in enumerate(zip(self.alg.a, self.alg.b)):
            signature = sum(((p & old).bit_count() % 2) << i for i, old in enumerate(self.old_vectors))
            groups.setdefault((a, signature), []).append(j)
        self._grouped_columns = tuple((a, signature, tuple(js)) for (a, signature), js in groups.items())
        self._grouped_strip_users = [[] for _ in self.alg.strip]
        self._grouped_old_users = [[] for _ in self.old_vectors]
        for j, (a, signature, _) in enumerate(self._grouped_columns):
            for vector, columns in ((a, self._grouped_strip_users), (signature, self._grouped_old_users)):
                while vector:
                    bit = vector & -vector
                    columns[bit.bit_length()-1].append(j)
                    vector ^= bit
        return self._grouped_columns

    def add_full_span_witness(self, witness):
        if witness in self.full_span_witnesses:
            raise ValueError('repeated full-span witness violates an existing exact constraint')
        b, alg = self.boolean, self.alg
        z3, ctx = b.z3, b.context
        ns = len(alg.strip)
        sw, pw = witness & ((1 << ns)-1), witness >> ns
        hits = [self.xselected[i] for i, row in enumerate(self.xrows)
                if ((row['pn'] & pw).bit_count() + (row['strip'] & sw).bit_count()) % 2]
        xhit = z3.Or(*hits) if hits else z3.BoolVal(False, ctx)
        groups = self._closure_groups()
        k = len(self.full_span_witnesses)
        gamma = [z3.Bool(f'grouped_closure_{k}_{j}', ctx) for j in range(len(groups))]
        for g, (_, _, js) in zip(gamma, groups):
            b.solver.add(z3.Or(xhit, z3.Not(g), z3.Or(*[b.selected[j] for j in js])))
        for i, old in enumerate(self.old_vectors):
            terms = [gamma[j] for j in self._grouped_old_users[i]]
            b.solver.add(z3.Or(xhit, b.xor(terms) == bool((old & pw).bit_count() % 2)))
        for i in range(ns):
            users = self.strip_users[i]
            if users:
                active = z3.Or(*[b.selected[j] for j in users])
                parity = b.xor([gamma[j] for j in self._grouped_strip_users[i]])
                b.solver.add(z3.Or(xhit, z3.Not(active), parity == bool(sw >> i & 1)))
        self.full_span_witnesses.append(witness)

    def solve(self, **kwargs):
        result = super().solve(**kwargs)
        result['grouped_encoding'] = {'source_sha256': SOURCE_SHA256,
            'original_columns': len(self.alg.a), 'grouped_columns': len(self._closure_groups()),
            'physical_selection_and_acceptance_unchanged': True}
        if kwargs.get('checkpoint'):
            path = Path(kwargs['checkpoint'])
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, indent=2)+'\n')
            temporary.replace(path)
        return result
