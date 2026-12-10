"""Refresh the saved-evidence map with explicit geometry and proxy scope."""
import json
from pathlib import Path

import numpy as np

import test_ic_escape_validation_map_20261208 as previous

ROOT = previous.ROOT
OUT = ROOT / 'code/docs/ic_escape_validation_map_20261209'
VERIFIED = '#087f5b'
PENDING = '#bd6a17'


def number_ranges(values):
    groups = []
    for value in sorted(values):
        if groups and value == groups[-1][-1] + 1:
            groups[-1].append(value)
        else:
            groups.append([value])
    return ', '.join(str(g[0]) if len(g) == 1 else f'{g[0]}–{g[-1]}' for g in groups)


def render(cases, name, row_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    font = Path('/tmp/NanumGothic-Regular.ttf')
    assert font.is_file(), 'Korean labels require the existing Nanum font.'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'pdf.fonttype': 42, 'svg.fonttype': 'path', 'axes.unicode_minus': False})
    fig, axes = plt.subplots(row_count, 3, figsize=(18, 8.4 if row_count == 1 else 14.4), squeeze=False)
    for ax, case in zip(axes.flat, cases):
        d, D = case['d'], case['D']
        L = D - 1
        shift = np.array([L, 0])
        ax.add_patch(Polygon([[-L, 0], [0, -L], [L, 0], [0, L]],
                             facecolor='#f6f8fa', edgecolor='#667789', linewidth=1.4, zorder=0))
        hardware = np.array(case['allocation_xy']) - shift
        ax.scatter(*hardware.T, s=4, c='#ccd4de', linewidths=0, zorder=1)
        for site in case['sites']:
            points = np.array(site['support_xy']) - shift
            verified = site['direct_escape_verified']
            color = VERIFIED if verified else PENDING
            outline = previous.hull([(x+dx, y+dy) for x, y in points
                                     for dx, dy in ((-.28, -.28), (-.28, .28),
                                                    (.28, -.28), (.28, .28))])
            ax.add_patch(Polygon(outline, facecolor=color, edgecolor='none',
                                 alpha=.19 if verified else .08, zorder=2))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=color,
                                 linewidth=1.35 if verified else .85,
                                 linestyle='-' if verified else (0, (3, 2)), zorder=3))
            ax.scatter(*points.T, s=11 if d == 3 else 9, c=color, linewidths=0,
                       alpha=.95 if verified else .75, zorder=4)
            ax.text(*points.mean(axis=0), str(site['site']), ha='center', va='center',
                    fontsize=8 if d == 3 else 10, fontweight='bold',
                    color='white' if verified else '#8c4b0c', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.20', facecolor=color if verified else 'white',
                              edgecolor=color, linewidth=.65, alpha=1))
        ids = [s['site'] for s in case['sites'] if s['direct_escape_verified']]
        total = len(case['sites'])
        ax.set_title(f'd = {d}    |    D = {D}', fontsize=18, fontweight='bold', color='#233247', pad=24)
        ax.text(.5, 1.025, f'직접 Escape 검증 {len(ids)}곳   ·   미검증 {total-len(ids)}곳',
                transform=ax.transAxes, ha='center', fontsize=12, color='#3e4f62')
        ax.text(.5, -.035, f'검증 위치 번호: {number_ranges(ids)}', transform=ax.transAxes,
                ha='center', fontsize=11, color=VERIFIED)
        ax.set(xlim=(-25.5, 25.5), ylim=(-25.5, 25.5), aspect='equal')
        ax.axis('off')
    fig.suptitle('직접 Escape 검증 위치', fontsize=25, fontweight='bold', color='#233247', y=.975)
    subtitle_y = .94 if row_count == 2 else .917
    legend_y = .928 if row_count == 2 else .895
    fig.text(.5, subtitle_y, '고정된 IC 배치 · 최종 패치 D = 15, 19, 23 · 2026-12-09 현재',
             ha='center', fontsize=12.5, color='#576678')
    handles = [Line2D([], [], c=VERIFIED, marker='o', linewidth=2, markersize=8,
                      label='초록 실선: IC → 직접 Escape 검증'),
               Line2D([], [], c=PENDING, marker='o', linestyle='--', markersize=8,
                      label='주황 점선: 직접 Escape 미검증'),
               Line2D([], [], c='#667789', linewidth=1.4,
                      label='최종 surface-code 데이터 외곽선')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, legend_y),
               ncol=3, frameon=False, fontsize=11.5)
    fig.text(.5, .105 if row_count == 1 else .069,
             '번호 하나 = IC 한 위치. 색 영역은 IC 데이터·보조 큐빗 묶음이며, Escape 회로 전체의 사용 영역이나 안정자 경계가 아닙니다.',
             ha='center', fontsize=10.5, color='#3e4f62')
    fig.text(.5, .078 if row_count == 1 else .052,
             'IC 배치·대체 회로 검증은 전 위치에 확보. 주황은 직접 Escape 검증이 미확보된 곳이며, 불가능 판정은 아닙니다.',
             ha='center', fontsize=10.5, color='#3e4f62')
    fig.text(.5, .051 if row_count == 1 else .035,
             '초록: 저장된 Clifford/Y 대체 회로의 상태 보존·단일 오류·승자 분기 검증. 실제 T 상태와 완전한 회로 거리의 인증은 별도입니다.',
             ha='center', fontsize=10, color='#657487')
    fig.text(.5, .024 if row_count == 1 else .018,
             '작은 패치에서 Escape 후 확장한 경로와 상태 이동 경로는 제외. 모든 패널은 같은 축척이며, 회색 점은 기존 할당 큐빗입니다.',
             ha='center', fontsize=10, color='#657487')
    fig.subplots_adjust(left=.02, right=.98, top=.755 if row_count == 1 else .825,
                        bottom=.18 if row_count == 1 else .115, hspace=.25, wspace=.055)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)


def test_render_current_direct_escape_map(monkeypatch):
    status_path = ROOT / 'code/docs/ic_direct_escape_resume_20261209/STATUS.json'
    status = previous.read(status_path)
    assert status['retained_direct_sites'] == 39
    assert status['missing_validated_direct_sites'] == 102
    assert status['new_circuits_adopted'] == 0
    monkeypatch.setattr(previous, 'OUT', OUT)
    monkeypatch.setattr(previous, 'render', render)
    # Reuse all original layout, circuit-hash, channel and fault-evidence checks.
    # Redirect every output so the historical figures remain intact.
    previous.test_render_saved_validation_map()
    manifest_path = OUT / 'manifest.json'
    manifest = previous.read(manifest_path)
    manifest.update(date='2026-12-09', new_simulations=False,
                    scope='Saved Clifford/Y-proxy evidence for fixed-position direct Escape; not T-state certification.',
                    color_meaning='IC starting locations with retained direct-Escape evidence, not the full Escape footprint.',
                    outline='Final surface-code DATA rectangle; ordinary boundary syndrome sites may lie outside.',
                    pending_meaning='Direct-Escape verification not secured; includes untested or rejected candidates, not an impossibility claim.',
                    IC_scope='Placement, circuit preservation and proxy postselection; non-Clifford T-state issues are not certified.')
    for path in (Path(__file__), status_path):
        manifest['evidence_source_sha256'][str(path.relative_to(ROOT))] = previous.sha(path)
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
