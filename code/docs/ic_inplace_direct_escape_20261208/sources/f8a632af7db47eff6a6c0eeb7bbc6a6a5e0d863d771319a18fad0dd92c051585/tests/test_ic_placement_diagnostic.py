"""Read-only IC geometry study; no escape, circuit edits, or optimality claim.

Run through collab.sh check pytest --target tests/test_ic_placement_diagnostic.py.
The reference domain is the actual standard surface-code used_set. It is a
declared analysis domain, not an assertion that an IC array already encodes that
surface code. Hardware links are unit-distance links between available sites.
Only actual IC support is reserved; no crosstalk guard band is required.
"""
import itertools
import json
import math
import os
from pathlib import Path

from cultiv import _ic_packing as geo


def _placement(sites, edges, shift):
    moved = frozenset(q + shift for q in sites)
    links = frozenset(frozenset(q + shift for q in e) for e in edges)
    return moved, links


def test_constructive_ic_arrays():
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    report = {
        'scope': 'IC support and gate geometry only; no Escape or noise performance',
        'domain': 'make_surface_code(D,D).used_set',
        'links': 'all unit-distance pairs within domain',
        'guard_band': 'none required; regular grid is conservative, not optimal',
        'rows': [], 'boundary_examples': [],
    }
    picture = None
    for d in (3, 5):
        support = geo.ic_support(d)
        sites, edges = support['active'], support['edges']
        assert support['declared_equals_active']
        assert len(sites) == {3: 15, 5: 42}[d]
        u0, u1, v0, v1 = geo.rectangle(sites)['bounds_uv']
        width, height = u1-u0, v1-v0
        # Integer (u,v) translations preserve the two lattice sublattices.
        origin = geo.physical(-u0, -v0)
        pitch_u, pitch_v = math.floor(width)+1, math.floor(height)+1
        for D in (15, 17, 19, 21, 25):
            available, surface_edges = geo.standard_patch(D)
            placements = []
            nx = math.floor((D-1-width)/pitch_u)+1
            ny = math.floor((D-1-height)/pitch_v)+1
            occupied = set()
            non_surface_links = set()
            for ix, iy in itertools.product(range(nx), range(ny)):
                shift = origin + geo.physical(ix*pitch_u, iy*pitch_v)
                moved, links = _placement(sites, edges, shift)
                assert moved <= available, (d, D, ix, iy, moved-available)
                assert not occupied.intersection(moved), (d, D, ix, iy)
                for e in links:
                    a, b = tuple(e)
                    assert a in moved and b in moved
                    assert abs(a-b) == 1, (d, D, e)
                occupied.update(moved)
                non_surface_links.update(links-surface_edges)
                placements.append({
                    'grid_index': [ix, iy], 'shift_xy': geo.xy(shift),
                    'sites_xy': geo.sorted_xy(moved),
                    'edges_xy': sorted([geo.sorted_xy(e) for e in links]),
                    'bounds_uv': geo.rectangle(moved)['bounds_uv'],
                })
            assert len(occupied) == nx*ny*len(sites)
            report['rows'].append({
                'd1': d, 'd2': D, 'ic_sites_each': len(sites),
                'bbox_uv': [width, height], 'grid_pitch_uv': [pitch_u, pitch_v],
                'grid_shape': [nx, ny], 'feasible_sites_lower_bound': nx*ny,
                'active_ic_qubits': len(occupied), 'available_qubits': len(available),
                'links_not_in_surface_stabilizer_edges': len(non_surface_links),
                'placements': placements,
            })
            if d == 5 and D == 19:
                picture = (available, placements)
        available, _ = geo.standard_patch(15)
        # A site centered along a side but shifted one unit too far outward.
        bad_shift = origin + geo.physical(-1, 4)
        bad, _ = _placement(sites, edges, bad_shift)
        good, _ = _placement(sites, edges, bad_shift+geo.physical(1, 0))
        assert bad-available
        assert good <= available
        report['boundary_examples'].append({
            'd1': d, 'd2': 15,
            'outside_before': geo.sorted_xy(bad-available),
            'outside_count_before': len(bad-available), 'outside_count_after': 0,
            'inward_shift_uv': [1, 0],
        })
    (out/'ic_placement_diagnostic.json').write_text(json.dumps(report, indent=2)+'\n')
    import matplotlib.pyplot as plt
    available, placements = picture
    fig, ax = plt.subplots(figsize=(8, 8))
    base_uv = [geo.uv(q) for q in available]
    ax.scatter(*zip(*base_uv), s=6, c='#dddddd', zorder=0)
    colors = plt.get_cmap('tab10')
    for i, row in enumerate(placements):
        color = colors(i)
        for edge in row['edges_xy']:
            pts = [geo.uv(complex(*q)) for q in edge]
            ax.plot(*zip(*pts), color=color, linewidth=1, alpha=.7)
        pts = [geo.uv(complex(*q)) for q in row['sites_xy']]
        ax.scatter(*zip(*pts), s=15, color=color)
        u0,u1,v0,v1 = row['bounds_uv']
        ax.text((u0+u1)/2, v1+.15, f'IC {i+1}', ha='center', fontsize=8)
    ax.set(xlabel='u', ylabel='v', aspect='equal',
           title='IC-only feasible example: d1=5, d2=19, 9 sites\nActual qubits and nearest-neighbor gates; no Escape claim')
    fig.tight_layout()
    fig.savefig(out/'ic_d5_d19_nine_sites.png', dpi=170)
    plt.close(fig)
    print('IC geometry:', [(r['d1'],r['d2'],r['feasible_sites_lower_bound']) for r in report['rows']])
