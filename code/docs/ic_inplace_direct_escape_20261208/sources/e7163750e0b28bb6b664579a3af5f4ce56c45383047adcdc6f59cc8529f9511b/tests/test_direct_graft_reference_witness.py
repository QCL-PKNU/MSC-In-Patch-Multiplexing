"""Check the actual reference circuit against the discovered two-gate witness."""
import json
import os
from pathlib import Path
import stim
from cultiv._construction._positioned_escape import make_positioned_escape,SiteFrame


def test_reference_detects_local_two_gate_fault():
    source=make_positioned_escape(dcolor=3,dsurface=15,frame=SiteFrame()).connected_circuit().flattened()
    coords={i:complex(*p[:2]) for i,p in source.get_final_qubit_coordinates().items()}
    circuit=stim.Circuit();count=0;measurements=0;witness=[]
    expected=[frozenset([4-1j,4+0j]),frozenset([4-1j,3-1j])]
    for inst in source:
        circuit.append(inst)
        if inst.name=='CX' and measurements>=14 and count<2:
            ts=inst.targets_copy()
            for a,b in zip(ts[::2],ts[1::2]):
                pair={coords[a.value],coords[b.value]}
                if pair==expected[count]:
                    anc=a.value if coords[a.value]==4-1j else b.value
                    data=b.value if anc==a.value else a.value
                    circuit.append('E',[stim.target_z(anc),stim.target_x(data)],1)
                    witness.append(dict(tick=circuit.num_ticks,ancilla=[4,-1],
                                        data=[coords[data].real,coords[data].imag]))
                    count+=1;break
        one=stim.Circuit();one.append(inst);measurements+=one.num_measurements
    assert count==2
    det,obs=circuit.compile_detector_sampler(seed=20261125).sample(128,separate_observables=True)
    assert det.any(axis=1).all()
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'reference_pair_control.json').write_text(json.dumps(dict(locations=witness,
        shots=128,detected_shots=int(det.any(axis=1).sum()),logical_flips=int(obs.sum())),indent=2)+'\n')
