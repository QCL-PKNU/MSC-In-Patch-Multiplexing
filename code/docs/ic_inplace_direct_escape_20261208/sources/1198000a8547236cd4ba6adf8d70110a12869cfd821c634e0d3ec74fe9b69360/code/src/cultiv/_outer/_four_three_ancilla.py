"""User-authorized three-ancilla diagnosis only. No production adoption.

An existing two-edge diagonal path collects one parity and uncomputes both
other ancillas. X is the Clifford dual of Z. No data site is reset.
"""
import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path
import stim
from cultiv._outer import _four_d4 as d4, _four_seam as fs
from cultiv._outer._boundary_frame_instrument import SignedSpan, projected_flows

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Primitive:
    path: tuple
    supports: tuple

    @property
    def support(self):
        return frozenset(q for s in self.supports for q in s)

    @property
    def ancillas(self):
        return frozenset(self.path)

    @property
    def measure(self):
        return self.path[0]

    def validate(self, *, strip, region, live_data, occupied=()):
        if len(self.path) != 3 or len(self.ancillas) != 3 or len(self.supports) != 3:
            raise ValueError('three distinct ancillas and three supports required')
        for q in self.support | self.ancillas:
            d4.point(q)
        if not all(d4.adjacent(a, b) for a, b in zip(self.path, self.path[1:])):
            raise ValueError('two unit-diagonal edges required')
        if not self.support or len(self.support) != sum(map(len, self.supports)) or len(self.support) > 8:
            raise ValueError('disjoint supports of nonzero total weight at most eight required')
        if self.ancillas & (self.support | set(live_data) | set(occupied)):
            raise ValueError('ancilla resets live or occupied information')
        if not self.support | self.ancillas <= set(region):
            raise ValueError('primitive outside reservation')
        if not self.support <= set(live_data) | set(strip) or not self.support & set(strip):
            raise ValueError('support must be data/strip and touch strip')
        if any(not d4.adjacent(q, a) for a, s in zip(self.path, self.supports) for q in s):
            raise ValueError('nonlocal data coupling')

    def circuit(self, *, basis, strip, region, live_data, occupied=()):
        if basis not in ('X', 'Z'):
            raise ValueError('CSS basis required')
        self.validate(strip=strip, region=region, live_data=live_data, occupied=occupied)
        data = sorted(self.support)
        positions = data + list(self.path)
        qi = {q: i for i, q in enumerate(positions)}
        a0, a1, a2 = [qi[q] for q in self.path]
        circ = stim.Circuit()
        for q, i in qi.items():
            circ.append('QUBIT_COORDS', [i], q)
        def layer(name, targets):
            circ.append(name, targets)
            circ.append('TICK')
        def cx(c, t):
            layer('CX', [c, t] if basis == 'Z' else [t, c])
        layer('R' if basis == 'Z' else 'RX', [a0, a1, a2])
        for a, support in zip(self.path, self.supports):
            for q in support:
                cx(qi[q], qi[a])
        cx(a2, a1)
        cx(a1, a0)
        cx(a2, a1)
        for a, support in reversed(list(zip(self.path[1:], self.supports[1:]))):
            for q in reversed(support):
                cx(qi[q], qi[a])
        layer('M' if basis == 'Z' else 'MX', [a0])
        layer('M' if basis == 'Z' else 'MX', [a1, a2])
        return {'circuit': circ, 'positions': dict(enumerate(positions)), 'n_data': len(data),
                'parity_record': 0, 'auxiliary_records': [1, 2], 'record_map': {0: (1, 0)},
                'basis': basis, 'variant': 'three-ancilla-V-rev-diagnostic'}


def verify_primitive(built):
    circuit, n = built['circuit'], built['n_data']
    actual = fs.flow_space(circuit)
    ideal = fs.flow_space(d4.ideal_parity(n, built['basis']))
    if actual['status'] != 'complete' or ideal['status'] != 'complete':
        return {'ok': False, 'reason': 'complete independent flow spaces unavailable'}
    paths = {}
    for key in ('flows', 'stim_flows'):
        projected = projected_flows(actual[key], built['record_map'], [], circuit.num_qubits, n)
        a, b = SignedSpan(projected, circuit.num_qubits), SignedSpan(ideal[key], circuit.num_qubits)
        raw = SignedSpan(actual[key], circuit.num_qubits)
        paths[key] = {
            'signed_equal_both_directions': all(a.member(f) == 'signed' for f in ideal[key])
                and all(b.member(f) == 'signed' for f in projected),
            'auxiliary_zero': [raw.member((0, 0, 0, 0, 1 << rec, 0)) == 'signed'
                               for rec in built['auxiliary_records']],
            'projected_rank': len(a.pivots), 'ideal_rank': len(b.pivots)}
    return {'ok': all(p['signed_equal_both_directions'] and all(p['auxiliary_zero'])
                       for p in paths.values()), 'paths': paths,
            'physical_acceptance': False, 'source_sha256': SOURCE_SHA256}


def enumerate_primitives(dom, *, data=None, loads=None):
    """Exhaust all three-site paths and disjoint adjacent supports, including empty relay supports.

    Fixed-Z active data and already saturated centres may prune enumeration;
    this cannot remove a realizable check for that concrete fixed-Z code.
    Both lattice orientations are included. Reversed paths have identical
    parity/support/centre occupancy, so one canonical leaf is the root.
    """
    strip = set(dom['strip'])
    live = set(dom['pdata']) | set(dom['ndata'])
    allowed = strip | live if data is None else set(data)
    loads = {} if loads is None else loads
    anc = strip | (set(dom['prod']) if dom.get('include_rho') else set())
    active = live if data is None else set(data)
    declared = set(dom['anc'])
    anc = {q for q in anc-active if loads.get(q, 0) < (dom['capacity'] if q in declared else 1)}
    region = set(dom['region']) | live
    result = []
    for middle in sorted(anc):
        for left, right in itertools.combinations(sorted(set(fs._diag(middle)) & anc), 2):
            path = (left, middle, right)
            options = []
            for a in path:
                neighbours = sorted((set(fs._diag(a)) & allowed)-set(path))
                options.append([s for n in range(len(neighbours)+1)
                                for s in itertools.combinations(neighbours, n)])
            for supports in itertools.product(*options):
                p = Primitive(path, supports)
                if len(p.support) != sum(map(len, supports)) or len(p.support) > 8 or not p.support & strip:
                    continue
                p.validate(strip=strip, region=region, live_data=active)
                result.append(p)
    return result
