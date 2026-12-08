"""Explain exact textual differences before judging corner circuit equality."""
import json
import os
from pathlib import Path
import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._positioned_escape import make_positioned_escape,SiteFrame


def test_reference_corner_comparison_diagnostic():
    e=make_direct_graft_escape(kind='corner',dsurface=15)
    ref=make_positioned_escape(dcolor=3,dsurface=15,frame=SiteFrame(),r_growing=3,r_end=2)
    expected=gen.stim_circuit_with_transformed_coords(ref.connected_circuit(),e.frame)
    a=list(e.circuit.flattened());b=list(expected.flattened())
    differences=[dict(index=i,actual=str(x),expected=str(y))
                 for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    exact=gen.stim_circuit_with_transformed_coords(ref.connected_circuit(),lambda q:14+(q-14))
    row=dict(lengths=[len(a),len(b)],differences=differences,
             same_with_exact_arithmetic_transform=e.circuit==exact)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'corner_comparison_diagnostic.json').write_text(json.dumps(row,indent=2)+'\n')
    assert len(a)==len(b)
    assert all(x.name=='DETECTOR' and y.name=='DETECTOR' and x.targets_copy()==y.targets_copy()
               for x,y in zip(a,b) if x!=y)
    assert e.circuit==exact
