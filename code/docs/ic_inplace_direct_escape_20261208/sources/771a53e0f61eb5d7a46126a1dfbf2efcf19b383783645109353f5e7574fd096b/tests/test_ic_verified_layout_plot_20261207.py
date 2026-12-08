"""Plot the verified subset of frozen layouts, without changing research evidence.

This checks correspondence to saved branch audits; it does not rerun circuits.
Run via collab.sh check pytest-outer-diagnostic --target this file.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / 'code/docs/ic_edge_first_layout_20261207'
COMBINED = ROOT / 'code/docs/ic_regular_escape_combined_20261207'
OLD = ROOT / 'code/docs/ic_edge_first_validation_20261207'
OUT = ROOT / 'code/docs/ic_verified_layout_plot_20261207'
KINDS = ('corner', 'edge', 'interior')
COLORS = dict(corner='#246ab1', edge='#df891f', interior='#258654')
EXPECTED = {
    (3, 15): (4, 12, 5), (3, 19): (4, 0, 13), (3, 23): (4, 20, 25),
    (5, 15): (4, 0, 0), (5, 19): (4, 4, 0), (5, 23): (4, 0, 1),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def hull(points):
    """Convex outline around qubit markers, for visual grouping only."""
    points = sorted(set(points))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(ps):
        out = []
        for p in ps:
            while len(out) > 1 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out
    return half(points)[:-1] + half(reversed(points))[:-1]


def draw(cases, name, rows, note=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    fig, axes = plt.subplots(rows, 3, figsize=(15.6, 10.9 if rows == 2 else 6.1),
                             squeeze=False)
    for ax, case in zip(axes.flat, cases):
        d, D = case['d'], case['D']
        shift = np.array([D-1, 0])
        allocation = np.array(case['allocation_xy']) - shift
        ax.scatter(allocation[:, 0], allocation[:, 1], s=3.2,
                   color='#e0e5e9', linewidths=0, zorder=1)
        L = D-1
        ax.plot([-L, 0, L, 0, -L], [0, -L, 0, L, 0], '--',
                lw=.85, color='#929eaa', zorder=2)
        for site in case['sites']:
            xy = np.array(site['support_xy']) - shift
            color = COLORS[site['location']]
            outline = hull([(x+dx, y+dy) for x, y in xy
                            for dx, dy in ((-.32, -.32), (-.32, .32),
                                           (.32, -.32), (.32, .32))])
            ax.add_patch(Polygon(outline, facecolor=color, edgecolor='none',
                                 alpha=.08, zorder=3))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=color,
                                 linewidth=.55, alpha=.65, zorder=4))
            ax.scatter(xy[:, 0], xy[:, 1], s=10.5, color=color,
                       linewidths=0, zorder=5)
        c, e, i = (case['counts'][k] for k in KINDS)
        ax.set_title(f'd = {d}     D = {D}     |     {c+e+i} ICs\n'
                     f'Corner {c}  +  Edge {e}  +  Interior {i}',
                     fontsize=12, linespacing=1.5, pad=8)
        ax.set_xlim(-25.5, 25.5)
        ax.set_ylim(-25.5, 25.5)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle('IC positions with validated Escape', fontsize=19, y=.98)
    handles = [Line2D([], [], marker='o', ls='', color=COLORS[k],
                      label=k.capitalize(), markersize=7) for k in KINDS]
    handles.append(Line2D([], [], marker='o', ls='', color='#ccd3da',
                          label='Hardware outside shown ICs', markersize=5))
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, .948 if rows == 2 else .92), fontsize=11)
    if note is None:
        note = ('Original positions and common coordinate scale retained. '
                'Only verified sites shown; d5 retains the original k = 2 endpoint.')
    fig.text(.5, .035 if rows == 2 else .025,
             'Each outlined cluster = one IC. Dots = physical qubits (data + ancilla). '
             'Dashed line = final patch boundary.\n'
             + note,
             ha='center', fontsize=10, color='#45515e', linespacing=1.6)
    fig.subplots_adjust(left=.025, right=.975, top=.86 if rows == 2 else .77,
                        bottom=.105 if rows == 2 else .13, hspace=.26, wspace=.09)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=190, facecolor='white')
    plt.close(fig)


def test_verified_layout_plot():
    source_csv = COMBINED / 'sites.csv'
    with source_csv.open(newline='') as f:
        source_rows = list(csv.DictReader(f))
    assert len(source_rows) == 138
    hashes = {str(source_csv.relative_to(ROOT)): sha(source_csv)}
    cases = []
    selected_rows = []
    for (d, D), expected in EXPECTED.items():
        lp = LAYOUTS / f'd{d}_D{D}.json'
        bp = (COMBINED if d == 3 else OLD) / f'd{d}_D{D}/branch_validation.json'
        layout, audit = read(lp), read(bp)
        assert audit['completed'] and audit['layout_sha256'] == sha(lp)
        for p in (lp, bp):
            hashes[str(p.relative_to(ROOT))] = sha(p)
        rows = [r for r in source_rows if (int(r['d']), int(r['D'])) == (d, D)]
        assert len(rows) == len(layout['layout']['selected']) == len(audit['sites'])
        selected, used = [], set()
        allocation = {tuple(q) for q in layout['allocation_xy']}
        for r, site, branch in zip(rows, layout['layout']['selected'], audit['sites']):
            assert int(r['index']) == site['index'] == branch['index']
            assert int(r['site']) == branch['site']
            assert (r['Escape_passed'] == 'True') == branch['passed']
            assert json.loads(r['origin']) == site['origin_xy']
            assert int(r['turn']) == site['turn']
            assert (r['reflected'] == 'True') == site['reflected']
            if not branch['passed']:
                continue
            assert r['IC_passed'] == 'True'
            assert branch['projected_full_DEM_equals_single']
            assert branch['no_cross_IC_fault_terms']
            support = {tuple(q) for q in site['support_xy']}
            assert len(support) == (15 if d == 3 else 42)
            assert support <= allocation and not support & used
            used.update(support)
            selected.append(dict(site, location=r['location'],
                                 protocol=r['protocol'], site=branch['site']))
            selected_rows.append(r)
        counts = Counter(s['location'] for s in selected)
        assert tuple(counts[k] for k in KINDS) == expected
        assert len(selected) == audit['validated_branches']
        cases.append(dict(d=d, D=D, counts={k: counts[k] for k in KINDS},
                          sites=selected, allocation_xy=layout['allocation_xy']))
    assert len(selected_rows) == 104
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'verified_sites.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)
    manifest = dict(source_sha256=hashes, plotting_script_sha256=sha(Path(__file__)),
                    verified_sites=104, d5_endpoint_k=2,
                    coordinates_repacked=False, new_circuit_simulations=False,
                    scope='Verified subset of frozen regular layouts; not a maximum packing claim',
                    cases=[dict(d=c['d'], D=c['D'], **c['counts'],
                                total=len(c['sites'])) for c in cases])
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    draw(cases, 'verified_layouts', rows=2)
    draw(cases[:3], 'verified_d3', rows=1)
    draw(cases[3:], 'verified_d5', rows=1)
