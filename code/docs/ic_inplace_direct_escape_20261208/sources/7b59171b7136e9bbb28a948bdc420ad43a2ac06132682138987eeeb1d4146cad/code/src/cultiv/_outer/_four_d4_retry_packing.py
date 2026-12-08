"""Pack complete individual d3 programs, output corrections and padded sites.

Every circuit operation is checked by the independent projection verifier.
The returned packing is a circuit equivalence result, not research adoption.
"""
import hashlib
from cultiv._outer import _four_seam as fs, _four_packing as packing
from cultiv._outer._four_packing_projection import verify_projection, verify_frame_projection


def native_reservation():
    sites = set()
    for side in fs.SIDE_ORDER:
        for colour in ('A','B'):
            layout = fs.layout_neighbour(3,side,f'g3o0k{colour}',fs._cached_reservation(3))
            if layout['status'] == 'valid':
                code = layout['n']
                sites.update(code.data)
                sites.update(t.measure for t in code.tiles if t.measure is not None)
    return frozenset(sites)


def pack_programs(programs, *, placements=None):
    if not programs:
        raise ValueError('complete programs required')
    reserved = native_reservation()
    units, frames, sources = {}, {}, {}
    for name, built in sorted(programs.items()):
        if built['proof'].get('complete_program_constructed') is not True:
            raise ValueError('a prefix is not a complete packing unit')
        circuit = built['circuit']
        units[name] = {'circuit':circuit,'positions':built['positions'],'reserved':reserved}
        frames[name] = built['output_frame']
        if not frames[name]:
            raise ValueError('complete physical output corrections required')
        sources[name] = {'noisy_program_digest':hashlib.sha256(str(circuit).encode()).hexdigest(),
                         'compiler_proof':built['proof']}
    packing.pack_output_frames(frames, {
        'qubit_maps':{n:{q:q for q in u['positions']} for n,u in units.items()},
        'record_maps':{n:range(u['circuit'].num_measurements) for n,u in units.items()}})
    footprints = {n:frozenset(u['positions'].values())|reserved for n,u in units.items()}
    lattice = packing.minimum_rectangular_lattice(footprints)
    if placements is None:
        px, py = lattice['pitch']
        placements = {name:{'translation':(px*(j%2),py*(j//2)),'start_tick':0}
                      for j,name in enumerate(sorted(units))}
    packed = packing.pack_circuits(units,placements,collect_origins=False)
    projection = verify_projection(units,placements,packed)
    converted = packing.pack_output_frames(frames,packed)
    frame_projection = verify_frame_projection(frames,converted,packed)
    ledger = packing.activation_ledger(packed)
    report = {'scope':'complete individual d3 noisy programs, all padded native sites, exact output records',
              'sources':sources,'lattice':lattice,'placements':placements,
              'projection':projection,'frame_projection':frame_projection,
              'n_qubits':packed['circuit'].num_qubits,'n_records':packed['circuit'].num_measurements,
              'n_layers':ledger['n_layers'],'activation_K':ledger['K'],'cost_label':ledger['label'],
              'common_layout_accepted':False,'production_acceptance':False,'full_goal_complete':False}
    return dict(packed,output_frames=converted,activation_ledger=ledger,report=report)


def pack_retry_batch(requests, *, placements=None):
    """requests[name] is (RetryFamily, k); arbitrary k0..6 batches are allowed."""
    return pack_programs({name:family.compile(k) for name,(family,k) in requests.items()},placements=placements)
