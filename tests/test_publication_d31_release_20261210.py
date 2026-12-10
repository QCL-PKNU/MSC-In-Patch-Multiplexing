"""Verify the saved research snapshot and render its English publication figure.

This check does not rerun circuits or modify the original experiment records.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np

from cultiv._construction._surface_code import make_surface_code
from test_ic_escape_validation_map_20261208 import hull


ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / 'code/docs/ic_verified_ten_panel_20261210'
OUT = COMBINED / 'en'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_manifest(base, entries):
    assert entries
    for name, digest in entries.items():
        path = (base / name).resolve(strict=True)
        path.relative_to(ROOT)
        assert sha(path) == digest, name


def test_publication_snapshot_and_english_figure():
    snapshot = read(ROOT / 'publication/research_snapshot_20261210.json')
    verify_manifest(ROOT, snapshot['files_sha256'])
    verify_manifest(ROOT, snapshot['preserved_paper_figure_sha256'])
    manifest = read(COMBINED / 'check_evidence/manifest.json')
    verify_manifest(COMBINED, manifest['artifact_sha256'])
    verify_manifest(ROOT, manifest['source_sha256'])
    d31_manifest_path = ROOT / manifest['d31_manifest']
    assert sha(d31_manifest_path) == manifest['d31_manifest_sha256']
    d31_manifest = read(d31_manifest_path)
    verify_manifest(ROOT, d31_manifest['source_sha256'])
    verify_manifest(d31_manifest_path.parent.parent, d31_manifest['artifact_sha256'])

    summary = read(COMBINED / 'summary.json')
    assert summary['completed'] and summary['all_shown_sites_IC_and_inplace_direct_Escape_verified']
    expected = {(3, 15): 12, (3, 19): 20, (3, 23): 24, (3, 27): 48, (3, 31): 72,
                (5, 15): 5, (5, 19): 8, (5, 23): 16, (5, 27): 20, (5, 31): 28}
    assert {(c['d'], c['D']): c['N'] for c in summary['cases']} == expected
    for case in summary['cases']:
        lp = ROOT / case['layout_path']
        layout = read(lp)
        vp = lp.parent.parent / f"validation/d{case['d']}_D{case['D']}"
        ic = read(vp / 'ic_million.json')
        branch = read(vp / 'branch_validation.json')
        assert ic['completed'] and branch['completed']
        assert ic['layout_sha256'] == branch['layout_sha256'] == sha(lp)
        assert ic['shots'] == 1_000_000 and branch['adaptive_trials'] == 10_000
        assert branch['validated_branches'] == case['N']
        assert branch['unresolved_branches'] == branch['trials_with_unresolved_winner'] == 0
        assert len(branch['sites']) == len(layout['layout']['selected']) == case['N']
        assert case['accepted'] == sum(b['accepted_trials'] for b in branch['sites'])
        assert case['accepted_errors'] == sum(b['accepted_errors'] for b in branch['sites'])
        assert sha(vp / 'branch_trials.npz') == branch['trials_sha256']
        verify_manifest(ROOT, branch['job_evidence_sha256'])
        for i, (site, b) in enumerate(zip(layout['layout']['selected'], branch['sites'])):
            assert b['site'] == i and b['index'] == site['index'] and b['passed']
            assert all(b[k] for k in ('ideal_256_shots', 'full_prefix_matches_frozen_IC_run',
                'projected_full_DEM_equals_single', 'winner_IC_data_never_reset', 'no_cross_IC_fault_terms'))
            jp = vp / 'jobs' / f"{site['job']:04d}.json"
            job = read(jp)
            assert job['completed'] and job['passed']
            assert job['audit']['complete_channel']['quantum_channel_preserved']
            assert all(job['audit']['single_faults'][key] == 0 for key in
                ('misdecoded', 'undetected', 'opposite_observable_collisions'))
            assert sha(jp.with_suffix('.stim')) == b['canonical_circuit_evidence_sha256']
        if case['D'] >= 27:
            canonical = read(vp / 'canonical_acceptance.json')
            assert canonical['completed']
            verify_manifest(ROOT, canonical['source_sha256'])
            assert set(canonical['exact_signed_channels']) == {str(j) for j in layout['canonical_jobs']}
            for channels in canonical['exact_signed_channels'].values():
                assert set(channels) == set('XYZ')
                assert all(t['holds'] and not t['opposite_holds'] for t in channels.values())
    assert summary['cases'][0]['accepted_errors'] == 1  # Preserve the older d3 D15 observation.
    d31 = [c for c in summary['cases'] if c['D'] == 31]
    assert [c['accepted'] for c in d31] == [8368, 7081]
    assert [c['accepted_errors'] for c in d31] == [0, 0]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'svg.fonttype': 'path', 'axes.unicode_minus': False})
    OUT.mkdir(exist_ok=True)
    green, ink, muted = '#087f5b', '#243449', '#52657b'
    fig, axes = plt.subplots(2, 5, figsize=(30, 16))
    fig.subplots_adjust(left=.048, right=.99, top=.825, bottom=.17, wspace=.035, hspace=.29)
    for ax, case in zip(axes.flat, summary['cases']):
        d, D, n = case['d'], case['D'], case['N']
        L = D - 1
        ax.add_patch(Polygon([[-L, 0], [0, -L], [L, 0], [0, L]],
            facecolor='#f7f9fb', edgecolor='#687a90', lw=1.2, zorder=0))
        for tile in make_surface_code(D, D).tiles:
            pts = np.array([[q.real - L, q.imag] for q in tile.data_set])
            if len(pts) >= 3:
                ax.add_patch(Polygon(hull(pts), facecolor='#6994b7' if tile.basis == 'X' else '#d78e8e',
                    edgecolor='none', alpha=.08, zorder=1))
        pts = np.asarray(case['allocation']) - [L, 0]
        ax.scatter(*pts.T, s=2.5, c='#cdd5df', linewidths=0, zorder=2)
        for i, site in enumerate(case['sites']):
            pts = np.asarray(site['support_xy']) - [L, 0]
            outline = hull([(x + dx, y + dy) for x, y in pts
                for dx, dy in ((-.22, -.22), (-.22, .22), (.22, -.22), (.22, .22))])
            ax.add_patch(Polygon(outline, facecolor=green, edgecolor='none', alpha=.17, zorder=3))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=green, lw=1, zorder=4))
            ax.scatter(*pts.T, s=4.5, c=green, linewidths=0, zorder=5)
            ax.text(*pts.mean(axis=0), f'N{i}', ha='center', va='center',
                fontsize=6.3 if d == 3 else 7.5, fontweight='bold', color='white', zorder=6,
                bbox=dict(boxstyle='round,pad=.12', facecolor=green, edgecolor=green, lw=.2))
        ax.set_title(f'D = {D}   |   {n}/{n} verified', fontsize=18, fontweight='bold', pad=28, color=ink)
        counts = case['counts']
        ax.text(.5, 1.018, f"Corners {counts['corner']} · Edges {counts['edge']} · Interior {counts['interior']}",
                transform=ax.transAxes, ha='center', fontsize=11.5, color=muted)
        ax.set(xlim=(-33, 33), ylim=(-33, 33), aspect='equal')
        ax.axis('off')
    for row, d in enumerate((3, 5)):
        box = axes[row, 0].get_position()
        fig.text(.022, (box.y0 + box.y1) / 2, f'd = {d}', ha='center', va='center',
                 rotation=90, fontsize=26, fontweight='bold', color=ink)
    fig.text(.5, .977, 'IC and in-place direct Escape · D = 15, 19, 23, 27, 31',
             ha='center', va='top', fontsize=29, fontweight='bold', color=ink)
    fig.text(.5, .932, 'Ten verified representative layouts · Same physical coordinate scale in every panel',
             ha='center', fontsize=16, color=muted)
    fig.legend(handles=[Patch(facecolor=green, edgecolor=green, alpha=.65,
        label='Green: IC + same-state, in-place direct Escape verified'),
        Line2D([], [], color='#687a90', lw=1.2, label='Grey: final surface-code data boundary')],
        loc='upper center', bbox_to_anchor=(.5, .905), ncol=2, frameon=False, fontsize=14)
    footer = [
        'Green regions include IC data and measurement ancillas. One actual passing IC is selected to Escape to final D per trial.',
        'Blank space is not proved impossible. Counts describe verified representative layouts, not maximum capacity. Site IDs are panel-local.',
        'Search coverage and selection histories differ across sizes; these counts alone do not establish a capacity scaling law.',
        'Scope: Clifford/Y proxy, existing single-fault criteria, original d=5 final static k=2. Actual T fidelity and full circuit distance D are not certified.',
    ]
    for y, line in zip((.137, .108, .079, .050), footer):
        fig.text(.5, y, line, ha='center', fontsize=12.5, color=muted)
    name = 'ic_direct_escape_d3_d5_D15_D19_D23_D27_D31'
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=240, facecolor='white')
    plt.close(fig)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        completed=True, language='en', adds_scientific_samples=False,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
            (Path(__file__), COMBINED / 'summary.json', COMBINED / 'check_evidence/manifest.json',
             ROOT / 'publication/research_snapshot_20261210.json')},
        figure_sha256={f'{name}.{ext}': sha(OUT / f'{name}.{ext}') for ext in ('png', 'pdf', 'svg')},
        verified_counts={str(d): [c['N'] for c in summary['cases'] if c['d'] == d] for d in (3, 5)},
        original_research_records_unchanged=True), indent=2) + '\n')

    # Check the local links in the publication entry points after rendering.
    for doc in (ROOT / 'README.md', ROOT / 'publication/REPRODUCING.md'):
        for target in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            assert (doc.parent / target.split('#')[0]).exists(), (doc, target)
