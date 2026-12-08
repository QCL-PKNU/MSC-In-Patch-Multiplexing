"""Read-only geometric diagnostics for the original d5 output boundary."""
import gen
import test_ic_edge_first_validation_20261207 as v
from cultiv._construction._escape_stage import make_post_escape_matchable_code,make_hybrid_code_round_chunk
from cultiv._construction._positioned_escape import _chunk_qubits


def test_endpoint_hardware_diagnostics():
    v.study.configure();rows=[]
    for D in (15,19,23):
        A=v.study.allocation(D);R=frozenset(q.conjugate() for q in A)
        target=make_post_escape_matchable_code(dcolor=5,dsurface=D)
        idle=make_hybrid_code_round_chunk(code=target,obs_basis='Y')
        real={q for q,i in idle.q2i.items() if any(t.is_qubit_target and t.value==i
              for op in idle.circuit.flattened() if op.name!='QUBIT_COORDS' for t in op.targets_copy())}
        ref=v.study.reference(5,D)
        rows.append(dict(D=D,reference_missing=v.study.atlas.cmp.xy(ref.required_qubits-R),
            target_data_missing=v.study.atlas.cmp.xy(target.data_set-R),
            target_used_missing=v.study.atlas.cmp.xy(target.used_set-R),
            actual_idle_missing=v.study.atlas.cmp.xy(real-R)))
    v.write(v.ROOT/'code/docs/ic_d5_endpoint_restore_20261207/geometry.json',rows)
