"""Controlled comparison: same seam and physical gates, changed new-data resets."""
import stim
from cultiv._construction._color_code import make_color_code
import ic_d5_d23_completion_20261209 as c


def physical_layers(circuit):
    coords={i:tuple(xy[:2]) for i,xy in circuit.get_final_qubit_coordinates().items()}
    layers=[[]]
    for op in circuit.flattened():
        if op.name=='MPP':break
        if op.name in ('DETECTOR','OBSERVABLE_INCLUDE','QUBIT_COORDS','SHIFT_COORDS'):continue
        if op.name=='TICK':layers.append([]);continue
        ts=op.targets_copy();step=2 if op.name in ('CX','CY','CZ','SWAP','ISWAP') else 1
        for i in range(0,len(ts),step):
            targets=tuple(('q',*coords[t.value]) if t.is_qubit_target else ('record',t.value) for t in ts[i:i+step])
            layers[-1].append((op.name,tuple(op.gate_args_copy()),targets))
    return [sorted(layer) for layer in layers]


def test_reference_initialization_is_controlled_change():
    selected=c.main.read(c.OUT/'validation_inputs.json')['selected_witness'];row=c.main.read(c.ROOT/selected)
    source_stage=c.ROOT/row['construction']['first_search']['stage_source']
    stage=c.main.read(source_stage);old=c.OUT/'attempts'/source_stage.with_suffix('.stim').name
    new=(c.ROOT/selected).with_suffix('.stim')
    a=physical_layers(stim.Circuit(old.read_text()));b=physical_layers(stim.Circuit(new.read_text()))
    assert len(a)==len(b)
    changes=[]
    for tick,(left,right) in enumerate(zip(a,b)):
        if left==right:continue
        unchanged_left=[x for x in left if x[0] not in ('RX','R','RZ')]
        unchanged_right=[x for x in right if x[0] not in ('RX','R','RZ')]
        assert unchanged_left==unchanged_right
        resets_a={x[2]:x[0] for x in left if x[0] in ('RX','R','RZ')}
        resets_b={x[2]:x[0] for x in right if x[0] in ('RX','R','RZ')}
        assert resets_a.keys()==resets_b.keys()
        for q in resets_a:
            if resets_a[q]!=resets_b[q]:changes.append(dict(tick=tick,xy=list(q[0][1:]),before=resets_a[q],after=resets_b[q]))
    assert len(changes)==201 and len({r['tick'] for r in changes})==1
    initial=make_color_code(5,obs_location='all').with_transformed_coords(c.study.atlas.SiteFrame(origin=24-2j))
    assert not {complex(*r['xy']) for r in changes}&initial.data_set
    c.study.atlas.write(c.OUT/'controlled_physical_comparison.json',dict(completed=True,
        old_circuit_sha256=c.study.sha(old),new_circuit_sha256=c.study.sha(new),
        same_seam_checks=True,same_tick_count=True,physical_tick_count=len(a)-1,
        all_other_physical_gates_equal=True,changes=changes,IC_data_untouched=True))
