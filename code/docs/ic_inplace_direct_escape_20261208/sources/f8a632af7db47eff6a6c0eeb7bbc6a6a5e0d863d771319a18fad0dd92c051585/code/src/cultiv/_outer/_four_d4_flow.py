"""Exact computational adapters for the frozen two-path flow-space judge.

Record-only, hidden-free generators are invariant under all future gates.
Keep them out of the active symbolic tableau, but return every generator.
The frozen parser and comparison code are used with private globals; no
global monkeypatch, omitted relation, or changed acceptance rule is needed.
"""

from types import FunctionType
import hashlib
from pathlib import Path

from cultiv._outer import _four_seam as fs

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _with_globals(function, **replacements):
    namespace = dict(function.__globals__, **replacements)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


class ActiveSymbolic(fs._Sym):
    def __init__(self, n):
        super().__init__(n)
        self.record_only = []
        self._span_signature = None
        self._span_pivots = None

    def _in_span_output(self, mx, mz):
        # Coefficients depend only on ordered Pauli columns. Record masks
        # and signs may change, so the signed product is always recomputed.
        signature = tuple(tuple(row[:4]) for row in self.g)
        n = self.n
        if signature != self._span_signature:
            pivots = {}
            for i, (px, pz, qx, qz) in enumerate(signature):
                vector = px | (pz << n) | (qx << (2*n)) | (qz << (3*n))
                combo = 1 << i
                while vector:
                    bit = vector.bit_length()-1
                    if bit not in pivots:
                        pivots[bit] = vector, combo
                        break
                    vector ^= pivots[bit][0]
                    combo ^= pivots[bit][1]
            self._span_signature, self._span_pivots = signature, pivots
        vector, combo = (mx << (2*n)) | (mz << (3*n)), 0
        while vector:
            bit = vector.bit_length()-1
            if bit not in self._span_pivots:
                return None
            vector ^= self._span_pivots[bit][0]
            combo ^= self._span_pivots[bit][1]
        acc = [0, 0, 0, 0, 0, 0, 0]
        while combo:
            bit = combo & -combo
            acc = self._mul(acc, self.g[bit.bit_length()-1])
            combo ^= bit
        return acc

    def _detach(self):
        active = []
        for row in self.g:
            if not (row[0] | row[1] | row[2] | row[3] | row[6]):
                self.record_only.append(row)
            else:
                active.append(row)
        self.g = active

    def measure(self, *args):
        super().measure(*args)
        self._detach()

    def eliminate(self, *args):
        super().eliminate(*args)
        self._detach()

    def unitary(self, inst):
        tableau = fs._gate_tableau(inst.name)
        targets = [t.value for t in inst.targets_copy()]
        arity = len(tableau)
        for start in range(0, len(targets), arity):
            qubits = targets[start:start+arity]
            support = sum(1 << q for q in qubits)
            for row in self.g:
                # Conjugating identity on this gate's support is exactly a
                # no-op, including the sign and input/record coordinates.
                if (row[2] | row[3]) & support:
                    fs._conj(row, tableau, qubits)


class SparseSpan(fs.SpanBasis):
    def product(self, combo):
        acc = (0, 0, 0, 0, 0, 0)
        while combo:
            bit = combo & -combo
            acc = fs.flow_mul(acc, self.flows[bit.bit_length()-1])
            combo ^= bit
        return acc


def flows_symbolic(circuit):
    instances = []
    def simulator(n):
        sim = ActiveSymbolic(n)
        instances.append(sim)
        return sim
    result = _with_globals(fs.flows_symbolic, _Sym=simulator)(circuit)
    if result['available']:
        result['flows'] += [tuple(row[:6]) for row in instances[0].record_only]
    return result


compare_flow_spaces = _with_globals(fs.compare_flow_spaces, SpanBasis=SparseSpan)
flow_space = _with_globals(fs.flow_space, flows_symbolic=flows_symbolic,
                           compare_flow_spaces=compare_flow_spaces)
verify_prefix_relations = _with_globals(fs.verify_prefix_relations, SpanBasis=SparseSpan)
