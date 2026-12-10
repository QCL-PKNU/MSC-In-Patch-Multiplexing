"""Complete individual d3 retry programs, retaining every failed attempt.

This implements the circuit family, including physical output corrections and
complete geometry for packing. It does not adopt a common layout, prove d5,
or replace the independent signed-prefix and full research acceptance judges.
"""
import copy
import hashlib

from cultiv import _packed_contract as pc
from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs, _four_d4_memory as memory
from cultiv._outer._four_d4_retry_compose import compose
from cultiv._outer._four_d4_retry_binding import verify_source_prefix


def native_signature(mem):
    native = mem._mem
    pending = []
    for block in native.round_layers:
        rows = []
        for op in block:
            args = list(op.args)
            if op.name == 'DETECTOR':
                args[2] -= native.sched.time
            rows.append((op.name, op.targets, args, op.tag, op.syms))
        pending.append(rows)
    needed = set(native.n.data) | {t.measure for t in native.n.tiles if t.measure is not None}
    return memory._freeze((vars(native.state), pending, native.layers_done % 6, native.stopped,
        native.n, native.sched.centres, native.sched.corner, native.sched.cx_orders,
        [(q, native.q2i[q]) for q in sorted(needed, key=str)]))


class RetryFamily:
    """Lazy full-program compiler with explicit source and continuation checks."""

    def __init__(self, *, corner, selected, program, noisy_source, body, output_frame):
        if type(corner) is not int or corner not in range(4) or selected not in fs.SIDE_ORDER:
            raise ValueError('individual d3 corner and side required')
        pin = hashlib.sha256(str(noisy_source.without_noise()).encode()).hexdigest()
        if pin != program['program_digest'] or pin != body['program_sha256']:
            raise ValueError('complete source/body digest differs')
        if not program['program_flow']['ok'] or program['table']['k'] != 0:
            raise ValueError('verified k0 source required')
        if set(program['decomposition']['spectators']) != set(fs.SIDE_ORDER)-{selected}:
            raise ValueError('selected side differs from verified physical body')
        self.program = copy.deepcopy(program)
        self.source = noisy_source.copy()
        self.corner, self.selected = corner, selected
        self.positions = {i: tuple(q) for q, i in body['q2i']}
        if (len(self.positions) != program['n_qubits'] or len(set(self.positions.values())) != len(self.positions)
                or set(self.positions) != set(range(program['n_qubits']))):
            raise ValueError('complete final qubit geometry required')
        if not output_frame:
            raise ValueError('physical output corrections required')
        from cultiv._outer._four_packing import pack_output_frames
        pack_output_frames({'source':output_frame}, {
            'qubit_maps':{'source':{q:q for q in self.positions}},
            'record_maps':{'source':range(noisy_source.num_measurements)}})
        self.frame = copy.deepcopy(output_frame)
        produced = {op['record_base']+j for op in body['ops'] for j in range(op['n_records'])}
        if any(row['sign'] not in (0, 1) or not set(row['records']) <= produced for row in self.frame):
            raise ValueError('output frame is not bound to physical body records')
        self.codes = {s: fs.layout_neighbour(3, s, cand, fs._cached_reservation(3))['n']
                      for s, cand in program['ctx_layout'].items()}
        if set(self.codes) != set(fs.SIDE_ORDER):
            raise ValueError('four actual neighbours required')
        self.fx = sfc.fixed_stream(3, corner)
        if self.fx['n_ic_layers'] % 6:
            raise ValueError('retry does not close native memory phase')
        self.factory = memory.factory(fs.neighbour_memory, cache_rounds=True, unbounded_symbols=True)
        self._baseline = None
        self._base_prefix = self.prefix(0)
        self.prefix_binding = verify_source_prefix(self.source, self._base_prefix['circuit'],
            boundary=self.program['table']['B_prep_global'])
        self.source_digest = pin
        self.source_noisy_digest = hashlib.sha256(str(self.source).encode()).hexdigest()

    def prefix(self, k):
        if type(k) is not int or k not in range(7):
            raise ValueError('retry index must be an integer in 0..6')
        q2i = {pc.key(q): i for q, i in sfc.production_sampler(3).master_q2i.items()}
        mems, sideq = {}, {}
        for slot, side in enumerate(fs.SIDE_ORDER):
            mems[side], sideq[side] = self.factory(self.codes[side], q2i, slot, self.corner, local_symbols=True)
        sch = fs.production_schedule(self.fx, mems, fs.ACTUAL_OFFSETS, k, q2i=q2i, side_qubits=sideq)
        problems = fs.schedule_problems(sch, self.fx, fs.ACTUAL_OFFSETS, k,
                                        n_measured={s:len(code.tiles) for s, code in self.codes.items()})
        if problems or any(self.positions.get(i) != tuple(q) for q, i in q2i.items()):
            raise ValueError('retry schedule or geometry differs')
        shift = k*self.fx['n_ic_layers']
        state = {s:(native_signature(mem), mem._mem.sched.time-shift//6, mem.layers_done % 6)
                 for s, mem in mems.items()}
        if k == 0:
            self._baseline = state
        elif state != self._baseline:
            raise ValueError('native state, pending buffer, or clock differs at retry boundary')
        circuit = sch['prod'].circuit(noiseless=False)
        if circuit.num_ticks+1 != self.program['table']['B_prep_global']+shift:
            raise ValueError('prefix does not end at source body boundary')
        return {'circuit':circuit, 'side_qubits':sideq, 'layer_shift':shift, 'k':k,
                'q2i':q2i, 'success_record_map':sch['gmap'],
                'native_continuation_verified':True}

    def compile(self, k):
        prefix = self._base_prefix if k == 0 and type(k) is int else self.prefix(k)
        if k == 0:
            circuit = self.source.copy()
            proof = {'layer_shift':0, 'record_shift':0, 'physical_gates_or_noise_changed':False}
        else:
            circuit, proof = compose(self.source, prefix['circuit'],
                boundary=self.program['table']['B_prep_global'], layer_shift=prefix['layer_shift'],
                side_qubits=prefix['side_qubits'], selected=self.selected,
                resume_layer=self.program['marks']['B_merge_end'])
        frame = copy.deepcopy(self.frame)
        for row in frame:
            row['records'] = [r+proof['record_shift'] for r in row['records']]
            if any(not 0 <= r < circuit.num_measurements for r in row['records']):
                raise ValueError('transported output correction outside complete program')
        return {'circuit':circuit, 'positions':dict(self.positions), 'output_frame':frame,
                'proof':dict(proof, k=k, native_continuation_verified=True,
                    source_program_digest=self.source_digest, source_noisy_digest=self.source_noisy_digest,
                    source_prefix_binding=self.prefix_binding,
                    complete_program_constructed=True, physical_acceptance=False,
                    signed_retry_prefix_acceptance='requires independent evidence')}

    def iter_programs(self, retries=range(7)):
        """Yield one complete circuit at a time instead of retaining all seven."""
        for k in retries:
            yield k, self.compile(k)
