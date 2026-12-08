"""Record actual interface supports before accepting a three-sided graft."""
import json
import os
from pathlib import Path

from cultiv._construction._direct_graft import load_direct_graft_candidate


def test_inventory_existing_interior_interfaces():
    candidate, _ = load_direct_graft_candidate('interior', halo=True)
    o = candidate.frame.origin
    sides = {
        'top': ({o, o + 3, o + 4}, lambda q: (q-o).imag < 0),
        'right': ({o+4, o+3+2j, o+2+3j},
                  lambda q: 3*(q-o).real+2*(q-o).imag > 15),
        'left': ({o, o+1+1j, o+2+3j},
                 lambda q: 3*(q-o).real-2*(q-o).imag < -1),
    }
    rows = []
    checks = [('fixed', t.basis, t.data_set) for t in candidate.fixed.tiles if t.data_set]
    checks += [('added', t.basis, t.data) for t in candidate.added]
    for source, basis, data in checks:
        touching = [name for name, (boundary, outside) in sides.items()
                    if data & boundary and any(outside(q) for q in data)]
        if data & candidate.initial.data_set:
            rows.append(dict(source=source, basis=basis,
                             data=[[q.real-o.real,q.imag-o.imag] for q in sorted(data,key=lambda q:(q.real,q.imag))],
                             crossing_sides=touching))
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'existing_interior_interfaces.json').write_text(json.dumps(rows,indent=2)+'\n')
