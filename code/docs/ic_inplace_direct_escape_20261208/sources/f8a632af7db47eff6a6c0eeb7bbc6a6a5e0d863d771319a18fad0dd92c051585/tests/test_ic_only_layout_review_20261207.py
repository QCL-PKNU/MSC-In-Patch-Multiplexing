"""Draw frozen IC-only layouts, reconciled with saved IC evidence.
No new Monte Carlo sampling, layout optimization, or Escape validation.
"""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'code/docs'
OUT = DOCS / 'ic_only_layout_review_20261207'
KINDS = ('corner', 'edge', 'interior')
COLORS = dict(corner='#246ab1', edge='#df891f', interior='#258654')
EXPECTED = {
    (3, 15): (4, 12, 5), (3, 19): (4, 16, 13), (3, 23): (4, 20, 25),
    (5, 15): (4, 4, 1), (5, 19): (4, 4, 4), (5, 23): (4, 8, 5),
}


def load_helper(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tests' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_paths(d, D):
    if d == 5:
        return (DOCS / f'ic_d5_transport_layout_20261207/layouts/d5_D{D}.json',
                DOCS / f'ic_d5_transport_complete_20261207/d5_D{D}/ic_million.json')
    if D == 19:
        return (DOCS / 'ic_d3_d19_inward_20261207/layouts/d3_D19.json',
                DOCS / 'ic_d3_d19_inward_20261207/d3_D19/ic_million.json')
    return (DOCS / f'ic_edge_first_layout_20261207/d3_D{D}.json',
            DOCS / f'ic_edge_first_validation_20261207/d3_D{D}/ic_million.json')


def draw(cases, hull):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 12.2))
    for ax, case in zip(axes.flat, cases):
        d, D = case['d'], case['D']
        shift = np.array([D-1, 0])
        allocation = np.array(case['allocation_xy']) - shift
        ax.scatter(allocation[:, 0], allocation[:, 1], s=3.2,
                   color='#dce2e8', linewidths=0, zorder=1)
        L = D-1
        ax.plot([-L, 0, L, 0, -L], [0, -L, 0, L, 0], '--',
                lw=.9, color='#8a96a3', zorder=2)
        for site in case['sites']:
            xy = np.array(site['support_xy']) - shift
            color = COLORS[site['location']]
            outline = hull([(x+dx, y+dy) for x, y in xy
                            for dx, dy in ((-.32, -.32), (-.32, .32),
                                           (.32, -.32), (.32, .32))])
            ax.add_patch(Polygon(outline, facecolor=color, edgecolor='none',
                                 alpha=.08, zorder=3))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=color,
                                 linewidth=.65, alpha=.7, zorder=4))
            ax.scatter(xy[:, 0], xy[:, 1], s=10.5, color=color,
                       linewidths=0, zorder=5)
        c, e, i = (case['counts'][k] for k in KINDS)
        ax.set_title(f'd = {d}     D = {D}     |     {c+e+i} parallel ICs\n'
                     f'Corner {c}  +  Edge {e}  +  Interior {i}',
                     fontsize=12, linespacing=1.5, pad=8)
        ax.set_xlim(-25.5, 25.5)
        ax.set_ylim(-25.5, 25.5)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle('Parallel injection + cultivation (IC only)', fontsize=21, y=.975)
    fig.text(.5, .943, 'Current verified placements  |  Each IC runs at its shown position',
             ha='center', fontsize=12, color='#45515e')
    handles = [Line2D([], [], marker='o', ls='', color=COLORS[k],
                      label=k.capitalize(), markersize=7) for k in KINDS]
    handles.append(Line2D([], [], marker='o', ls='', color='#cbd2da',
                          label='Other allocated qubits', markersize=5))
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, .928), fontsize=11)
    fig.text(.5, .082,
             'One outlined group = one IC; colored dots = its full data + ancilla support. All panels use the same coordinate scale.\n'
             'Group outlines are visual guides, not stabilizers. Dashed diamond = reference outline of the eventual D patch.\n'
             'During IC, each small color code retains its own boundaries; full-D surface-code checks are not running.',
             ha='center', fontsize=10, color='#45515e', linespacing=1.65)
    fig.text(.5, .021,
             'Evidence: disjoint supports; collision-free schedule; per-IC noisy traces and detector error models match standalone IC.\n'
             'Saved sampling: 1,000,000 parallel shots per panel, p = 0.0001, independent depolarizing noise, Clifford/Y proxy. No Escape shown.',
             ha='center', fontsize=9.5, color='#45515e', linespacing=1.65)
    fig.subplots_adjust(left=.025, right=.975, top=.86, bottom=.17, hspace=.25, wspace=.09)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'ic_only_layouts.{ext}', dpi=190, facecolor='white')
    plt.close(fig)


def test_ic_only_layout_review():
    geometry = load_helper('test_ic_regular_layout_analysis_20261207')
    plot_helpers = load_helper('test_ic_verified_layout_plot_20261207')
    hashes = {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))}
    for helper in (geometry, plot_helpers):
        p = Path(helper.__file__)
        hashes[str(p.relative_to(ROOT))] = sha(p)
    cases, summary = [], []
    for (d, D), expected in EXPECTED.items():
        lp, ep = source_paths(d, D)
        layout, evidence = read(lp), read(ep)
        assert evidence['completed'] and evidence['layout_sha256'] == sha(lp)
        assert evidence['physical_sites'] == layout['layout']['selected']
        assert (evidence['d1'], evidence['D']) == (d, D)
        assert evidence['shots'] == 1_000_000 and evidence['p'] == .0001
        assert evidence['final_Escape_acceptance'] is None
        for flag in ('every_IC_has_disjoint_full_data_and_ancilla_support',
                     'noisy_per_wire_trace_equal', 'projected_detector_DEM_equal',
                     'no_cross_IC_noise_mechanisms', 'nearest_neighbor_CX',
                     'no_simultaneous_CX_collisions'):
            assert evidence[flag], (d, D, flag)
        assert evidence['max_DEM_probability_delta'] == 0
        sp = geometry.SOURCE / f'd3_D{D}/inventory.json'
        seed = geometry.support(next(s for s in read(sp)['sites']
                                     if geometry.original(s, D) and s['turn'] == 0))
        for p in (lp, ep, sp):
            hashes[str(p.relative_to(ROOT))] = sha(p)
        for noise in ('ideal', 'noisy'):
            cp = ep.parent / f'ic_{noise}.stim'
            canonical = str(stim.Circuit(cp.read_text())).encode()
            assert hashlib.sha256(canonical).hexdigest() == evidence[f'{noise}_sha256']
            hashes[str(cp.relative_to(ROOT))] = sha(cp)
        allocation = {tuple(q) for q in layout['allocation_xy']}
        used, sites = set(), []
        for site in layout['layout']['selected']:
            support = {tuple(q) for q in site['support_xy']}
            assert len(support) == (15 if d == 3 else 42)
            assert support <= allocation and not support & used
            used.update(support)
            sites.append(dict(site, location=geometry.seed_kind(site, D, seed)))
        counts = Counter(s['location'] for s in sites)
        assert tuple(counts[k] for k in KINDS) == expected
        assert len(sites) == evidence['parallel_ICs'] == sum(expected)
        assert len(used) == evidence['active_qubits']
        assert len(allocation) == evidence['allocation_qubits']
        cases.append(dict(d=d, D=D, counts={k: counts[k] for k in KINDS},
                          sites=sites, allocation_xy=layout['allocation_xy']))
        summary.append(dict(d=d, D=D, **{k: counts[k] for k in KINDS}, total=len(sites),
                            active_qubits=len(used), allocation_qubits=len(allocation),
                            shots=evidence['shots'],
                            individual_IC_acceptance=evidence['individual_acceptance'],
                            at_least_one_passed=evidence['at_least_one_passed']))
    assert sum(len(c['sites']) for c in cases) == 141
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        scope='Frozen verified regular IC placements; no unrestricted maximum claim; Escape excluded.',
        new_simulations=False, coordinates_changed=False,
        location_definition='Original d3 injection seed touches two/one/zero outer boundaries.',
        shaded_outlines='Convex footprint grouping only, not stabilizer boundaries.',
        source_sha256=hashes, cases=summary), indent=2) + '\n')
    (OUT / 'geometry.json').write_text(json.dumps(cases, indent=2) + '\n')
    with (OUT / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    draw(cases, plot_helpers.hull)

