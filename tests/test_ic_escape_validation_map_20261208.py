"""Render saved IC/direct-Escape evidence on the unchanged six layouts.

This artifact generator reconciles positions and evidence hashes. It does not
run new circuit simulations or extend any scientific validation claim.
"""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'code/docs'
OUT = DOCS / 'ic_escape_validation_map_20261208'
ENGLISH = os.environ.get('IC_ESCAPE_MAP_LANGUAGE') == 'en'
if ENGLISH:
    OUT = OUT / 'en'
IC = '#3478bd'
ESCAPE = '#16815d'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hull(points):
    points = sorted(set(map(tuple, points)))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        result = []
        for p in seq:
            while len(result) >= 2 and cross(result[-2], result[-1], p) <= 0:
                result.pop()
            result.append(p)
        return result
    return half(points)[:-1] + half(reversed(points))[:-1]


def render(cases, name, row_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    korean_font = Path('/tmp/NanumGothic-Regular.ttf')
    ko = not ENGLISH and korean_font.is_file()
    if ko:
        font_manager.fontManager.addfont(korean_font)
    family = font_manager.FontProperties(fname=korean_font).get_name() if ko else 'DejaVu Sans'
    plt.rcParams.update({'font.family': family, 'pdf.fonttype': 42, 'axes.unicode_minus': False,
                         'svg.fonttype': 'path'})
    fig, axes = plt.subplots(row_count, 3, figsize=(18, 7.9 if row_count == 1 else 13.7),
                             squeeze=False)
    for ax, case in zip(axes.flat, cases):
        d, D = case['d'], case['D']
        L = D-1
        shift = np.array([L, 0])
        diamond = np.array([[-L, 0], [0, -L], [L, 0], [0, L]])
        ax.add_patch(Polygon(diamond, facecolor='#f5f7fa', edgecolor='#566473',
                             linewidth=1.3, zorder=0))
        allocation = np.array(case['allocation_xy'])-shift
        ax.scatter(*allocation.T, s=4.2, color='#d1d8df', linewidths=0, zorder=1)
        # Each footprint includes the frozen data and ancilla support. Its
        # convex envelope is a visual grouping, not a stabilizer boundary.
        for site in case['sites']:
            xy = np.array(site['support_xy'])-shift
            verified = site['direct_escape_verified']
            color = ESCAPE if verified else IC
            outline = hull([(x+dx, y+dy) for x, y in xy
                            for dx, dy in ((-.30, -.30), (-.30, .30),
                                           (.30, -.30), (.30, .30))])
            ax.add_patch(Polygon(outline, facecolor=color, edgecolor='none',
                                 alpha=.15 if verified else .07, zorder=2))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=color,
                                 linewidth=1.1 if verified else .6,
                                 linestyle='-' if verified else (0, (3, 2)), zorder=3))
            ax.scatter(*xy.T, s=10.0 if d == 3 else 8.5, color=color,
                       linewidths=0, alpha=.9, zorder=4)
            center = xy.mean(axis=0)
            ax.text(*center, str(site['site']), ha='center', va='center',
                    fontsize=7.2 if d == 3 else 9, fontweight='bold',
                    color='white' if verified else '#20568c', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.19',
                              facecolor=color if verified else 'white',
                              edgecolor=color, linewidth=.55, alpha=.98))
        total = len(case['sites'])
        n = sum(s['direct_escape_verified'] for s in case['sites'])
        ax.set_title(f'd = {d}   |   D = {D}', fontsize=17, fontweight='bold',
                     color='#243244', pad=25)
        count_text = (f'IC만 {total-n}자리    |    IC → Escape {n}자리    |    전체 {total}자리' if ko else
                      f'{total-n} IC only    /    {n} IC + direct Escape    /    {total} total')
        ax.text(.5, 1.017, count_text,
                transform=ax.transAxes, ha='center', va='bottom', fontsize=10.8,
                color='#4c5969')
        ax.set_xlim(-25.4, 25.4)
        ax.set_ylim(-25.4, 25.4)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle('IC · Escape 위치별 검증 현황' if ko else 'IC and direct Escape: verified locations', fontsize=23,
                 fontweight='bold', color='#243244', y=.974)
    fig.text(.5, .941 if row_count == 2 else .919,
             '최종 D 패치  |  고정된 IC 배치  |  2026-12-08 기록 기준' if ko else
             'Fixed final D patch  |  Frozen IC positions  |  Evidence as of 2026-12-08',
             ha='center', fontsize=12, color='#566473')
    handles = [Line2D([], [], color=IC, marker='o', linestyle='--', markersize=7,
                      label='IC만 검증됨' if ko else 'IC verified; direct Escape unverified'),
               Line2D([], [], color=ESCAPE, marker='o', linestyle='-', markersize=7,
                      label='IC → 직접 Escape 검증됨' if ko else 'IC + direct Escape verified'),
               Line2D([], [], color='#566473', linewidth=1.3,
                      label='최종 D 패치 기준 경계' if ko else 'Final D-patch reference outline')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, .925 if row_count == 2 else .894), fontsize=11)
    notes = ('번호 하나 = IC 한 자리 (site 번호는 0부터). 색 점은 해당 IC의 데이터·보조 큐빗, 회색 점은 나머지 할당 큐빗. 여섯 그림은 같은 축척.\n'
             '직접 Escape: IC를 옮기지 않고 고정된 최종 D 영역에 연결. 작은 패치에서 Escape 후 확장하거나 상태를 이동한 경로는 제외.' if ko else
             'Each numbered group is one IC (site IDs start at 0); dots show its data + ancilla qubits. Same scale in all panels.\n'
             'Direct Escape keeps the IC in place and grafts to the fixed full-D region; small-L and state-transfer routes are excluded.')
    fig.text(.5, .064, notes,
             ha='center', va='center', fontsize=10, color='#47576a', linespacing=1.6)
    fig.text(.5, .021,
             '저장된 상태 보존·단일 오류·승자 분기 검증 범위이며, 전체 회로 거리 D의 증명은 아님. 색 테두리는 IC 묶음 표시이며 안정자 경계가 아님.' if ko else
             'Saved channel / single-fault / branch checks; not a proof of circuit distance D. Footprint outlines are visual guides, not stabilizers.',
             ha='center', fontsize=9.5, color='#677587')
    fig.subplots_adjust(left=.02, right=.98, top=.855 if row_count == 2 else .79,
                        bottom=.115 if row_count == 2 else .17, hspace=.21, wspace=.055)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)


def test_render_saved_validation_map():
    geometry_path = DOCS / 'ic_verified_only_20261208/geometry.json'
    ic_manifest_path = geometry_path.with_name('manifest.json')
    audit_dir = DOCS / 'ic_escape_scope_audit_20261208'
    scope_path = audit_dir / 'manifest.json'
    rows_path = audit_dir / 'sites.csv'
    direct_dir = DOCS / 'ic_inplace_direct_escape_20261208'
    route_path = direct_dir / 'direct_only_routes.json'
    status_path = direct_dir / 'STATUS.json'
    contract_path = direct_dir / 'contract.json'
    cases = read(geometry_path)
    ic_manifest, scope = read(ic_manifest_path), read(scope_path)
    routes, status, contract = read(route_path), read(status_path), read(contract_path)
    with rows_path.open(newline='') as f:
        saved_rows = list(csv.DictReader(f))
    by_site = {(int(r['d']), int(r['D']), int(r['site'])): r for r in saved_rows}
    assert len(by_site) == len(saved_rows) == 141
    source_hashes = {}
    def record(path):
        key = str(path.relative_to(ROOT))
        if key not in source_hashes:
            source_hashes[key] = sha(path)
        return source_hashes[key]
    for p in (Path(__file__), geometry_path, ic_manifest_path, scope_path,
              rows_path, route_path, status_path, contract_path):
        record(p)
    assert not ic_manifest['escape_validation_claimed']
    assert status['new_circuits_adopted'] == 0
    summaries, mapped_rows = [], []
    seen = set()
    for case in cases:
        d, D = case['d'], case['D']
        name = f'd{d}_D{D}'
        frozen = contract['layouts'][name]
        layout_path = ROOT / frozen['path']
        assert record(layout_path) == frozen['sha256']
        assert record(layout_path) == ic_manifest['source_sha256'][frozen['path']]
        selected = read(layout_path)['layout']['selected']
        route = next(c for c in routes['cases'] if c['case'] == name)
        status_case = next(c for c in status['cases'] if c['case'] == name)
        summary_case = next(c for c in scope['cases'] if (c['d'], c['D']) == (d, D))
        assert route['layout_sha256'] == frozen['sha256']
        assert len(case['sites']) == len(selected) == len(route['sites']) == status_case['total']
        allocation = {tuple(q) for q in case['allocation_xy']}
        used = set()
        for number, (site, raw, route_site) in enumerate(zip(case['sites'], selected, route['sites'])):
            assert {k: v for k, v in site.items() if k != 'location'} == raw
            row = by_site[d, D, number]
            seen.add((d, D, number))
            for key in ('index', 'job', 'turn'):
                assert site[key] == int(row[key]) == route_site[key]
            assert site['origin_xy'] == json.loads(row['origin_xy']) == route_site['origin_xy']
            assert site['reflected'] == (row['reflected'] == 'True') == route_site['reflected']
            assert site['location'] == row['location'] == route_site['location']
            points = {tuple(q) for q in site['support_xy']}
            assert len(points) == (15 if d == 3 else 42)
            assert points <= allocation and not (points & used)
            used |= points
            direct = row['direct_in_place_to_D'] == 'True'
            assert direct == route_site['requested_direct_route_available']
            for key in ('saved_XYZ_and_single_fault_audits_passed',
                        'saved_parallel_branch_audit_passed'):
                assert row[key] == 'True'
            for key in ('job_evidence', 'canonical_circuit'):
                assert record(ROOT / row[key]) == scope['source_sha256'][row[key]]
            if direct:
                job = read(ROOT / row['job_evidence'])
                assert row['saved_protocol'] == 'previous_direct_graft'
                assert job['passed'] and job['audit']['passed']
                assert job['audit']['complete_channel']['quantum_channel_preserved']
                assert all(job['audit']['single_faults'][k] == 0 for k in
                           ('misdecoded', 'undetected', 'opposite_observable_collisions'))
            site['site'] = number
            site['direct_escape_verified'] = direct
            mapped_rows.append(dict(d=d, D=D, site=number, index=site['index'],
                                    location=site['location'], origin_xy=json.dumps(site['origin_xy']),
                                    IC_verified=True, direct_Escape_verified=direct))
        counts = Counter(s['location'] for s in case['sites'] if s['direct_escape_verified'])
        assert {k: counts[k] for k in ('corner', 'edge', 'interior')} == status_case['retained_direct']
        n = sum(counts.values())
        assert n == route['direct_sites'] == summary_case['direct_total']
        summaries.append(dict(d=d, D=D, total=len(case['sites']),
                              IC_only=len(case['sites'])-n, IC_and_direct_Escape=n))
    assert seen == set(by_site)
    assert sum(r['IC_and_direct_Escape'] for r in summaries) == status['retained_direct_sites'] == 39
    assert sum(r['IC_only'] for r in summaries) == status['missing_validated_direct_sites'] == 102
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('sites', mapped_rows), ('summary', summaries)):
        with (OUT / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    render(cases, 'validation_map_all', 2)
    for d in (3, 5):
        render([c for c in cases if c['d'] == d], f'validation_map_d{d}', 1)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        date='2026-12-08', new_simulations=False, coordinates_changed=False,
        scope='Saved IC evidence and fixed-D direct-in-place Escape evidence only.',
        site_numbers='0-based site column in the scope-audit sites.csv',
        outline='Reference final-D diamond; IC footprints include data and ancillas.',
        evidence_source_sha256=source_hashes, cases=summaries,
        figure_sha256={p.name: sha(p) for p in sorted(OUT.glob('validation_map_*.*'))},
    ), indent=2) + '\n')
