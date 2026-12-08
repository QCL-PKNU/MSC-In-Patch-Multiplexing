"""Select existing audited experiments with all four corners; no new shots."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'code/docs/ic_corner_inclusive_20261126'
OUT = ROOT / 'code/docs/ic_four_corners_selected_20261207'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_select_existing_four_corner_experiments():
    report = SOURCE / 'final_report'
    old = read(report / 'summary.json')
    positions = read_csv(report / 'selected_positions.csv')
    locations = read_csv(report / 'location_summary.csv')
    source_paths = [report / name for name in
                    ('summary.json', 'summary.csv', 'selected_positions.csv', 'location_summary.csv')]
    selected, selected_sites, selected_locations, manifests = [], [], [], []
    for d in (3, 5):
        for D in (15, 19, 23):
            eligible = [r for r in old['rows'] if (r['d'], r['D']) == (d, D)
                        and r['original_corners'] == 4]
            row = max(eligible, key=lambda r: r['N'])
            folder = SOURCE / f'd{d}_D{D}'
            packing_path = folder / 'packing.json'
            pointer_path = folder / 'selected_experiments.json'
            packing, pointers = read(packing_path), read(pointer_path)
            pointer = next(p for p in pointers['experiments'] if p['experiment'] == row['experiment'])
            manifest_path = ROOT / row['experiment'] / 'manifest.json'
            result_path = ROOT / row['experiment'] / 'result.json'
            assert digest(packing_path) == pointers['packing_sha256']
            assert digest(manifest_path) == pointer['manifest_sha256']
            assert digest(result_path) == pointer['result_sha256']
            manifest, result = read(manifest_path), read(result_path)
            chosen_pack = packing['four_corner_packing']
            assert chosen_pack['optimal'] and chosen_pack['lower'] == chosen_pack['upper'] == row['N']
            assert manifest['layout'] == chosen_pack['selected']
            assert manifest['packing_sha256'] == digest(packing_path)
            assert row['shots'] == manifest['shots'] == result['shots'] == 1_000_000
            assert row['final_accepted'] == result['final_accepted']
            assert row['accepted_errors'] == result['final_errors']
            assert row['final_acceptance'] == row['final_accepted'] / row['shots']
            key = (str(d), str(D), row['variant'])
            site_rows = [s for s in positions if (s['d'], s['D'], s['variant']) == key]
            counts = Counter(s['location'] for s in site_rows)
            assert len(site_rows) == row['N'] == len(manifest['layout'])
            assert sum(s['original_corner'] == 'True' for s in site_rows) == 4
            assert all(counts[k] == row[k] for k in ('corner', 'edge', 'interior'))
            occupied = set()
            for site in manifest['layout']:
                support = {tuple(xy) for xy in site['support_xy']}
                assert not support & occupied
                occupied.update(support)
            selected.append(row)
            manifests.append(manifest)
            selected_sites.extend(site_rows)
            selected_locations.extend(s for s in locations if (s['d'], s['D'], s['variant']) == key)
            source_paths.extend((packing_path, pointer_path, manifest_path, result_path))
    before = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'summary.csv', selected)
    write_csv(OUT / 'selected_positions.csv', selected_sites)
    write_csv(OUT / 'location_summary.csv', selected_locations)
    selection = dict(selected_on='2026-12-07',
        user_request='코너 네 곳 모두 포함으로 가자. 그게 좀 더 그림이 예쁠거 같다.',
        policy='Require all four original corners, then maximize IC count over audited candidates.',
        source_report=str(report.relative_to(ROOT)), new_simulation_shots=0,
        existing_shots_selected=sum(r['shots'] for r in selected),
        rows=selected, conditions=old['conditions'], limitations=old['limitations'],
        source_sha256=before)
    (OUT / 'selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
    lines = ['네 코너를 모두 포함하는 기준 배치 (선택일: 2026-12-07)',
             '사용자 선택: 네 코너를 필수로 포함하고, 검증된 후보 안에서 IC 총개수를 최대화한다.',
             '기존 완료된 배치별 100만 회 결과를 선택했다. 새 시뮬레이션 샷은 생성하지 않았다.',
             'd5, D=15는 four_corners N=5를 사용한다. 기존 N=6 실험은 비교 기록으로 보존한다.',
             '', 'd | D | 코너 | 변 | 내부 | 총 IC | 최종 수락/전체 시도 | 최종 수락률']
    for r in selected:
        lines.append(f"{r['d']} | {r['D']} | {r['corner']} | {r['edge']} | {r['interior']} | "
                     f"{r['N']} | {r['final_accepted']}/{r['shots']} | {r['final_acceptance']:.4%}")
    lines.extend(['', '같은 D에서는 d3/d5가 같은 하드웨어(513/785/1121개 물리 큐비트)를 사용한다.',
                  'p=1e-4, gap>=20, 성공한 IC 중 균등 선택, 같은 상태에서 Escape 한 번.',
                  '정리 리셋은 이상적 0시간이며 Clifford/Y proxy이다.',
                  '최종 수락률의 분모는 전체 시도 수이다. 수락은 무오류 보장을 의미하지 않는다.',
                  '모든 위치의 Escape 설계에 대한 전역 최대나 전체 회로의 거리 D 증명은 아니다.',
                  '배치도는 실제 저장된 IC 전체 사용 큐비트(보조 큐비트 포함)를 그린다.',
                  '네 코너를 포함하지만 변·내부까지 회전 대칭인 배치를 새로 설계한 것은 아니다.'])
    (OUT / 'report.txt').write_text('\n'.join(lines) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    colors = dict(corner='#2166ac', edge='#dc8b28', interior='#25844f')
    fig, axes = plt.subplots(2, 3, figsize=(15, 11))
    for ax, row, manifest in zip(axes.flat, selected, manifests):
        d, D, L = row['d'], row['D'], row['D'] - 1
        available = np.array(manifest['allocation_xy'])
        ax.scatter(available[:, 0], available[:, 1], s=4, color='#d9dee3', zorder=1)
        ax.plot([0, L, 2*L, L, 0], [0, -L, 0, L, 0], '--', color='#627080', lw=.8, zorder=2)
        sites = [s for s in selected_sites if int(s['d']) == d and int(s['D']) == D]
        for i, (site, stats) in enumerate(zip(manifest['layout'], sites)):
            q = np.array(site['support_xy'])
            kind = stats['location']
            ax.scatter(q[:, 0], q[:, 1], s=12, color=colors[kind], zorder=3)
            x, y = q.mean(axis=0)
            ax.text(x, y, f'{kind[0].upper()}{i+1}', ha='center', va='center', fontsize=6,
                    bbox=dict(boxstyle='round,pad=.12', fc='white', alpha=.9, ec='none'), zorder=4)
        ax.set_title(f"d = {d}, D = {D}  |  {row['N']} ICs\n"
                     f"Corner {row['corner']}   Edge {row['edge']}   Interior {row['interior']}",
                     fontsize=12, color='#243445', pad=10)
        ax.set_xlim(-3, 47)
        ax.set_ylim(-25, 25)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle('Selected layouts: all four original corners included', fontsize=18, y=.98)
    legend = [Line2D([], [], marker='o', linestyle='none', color=c, label=k.title())
              for k, c in colors.items()]
    legend.append(Line2D([], [], linestyle='--', color='#627080', label='Final data boundary'))
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .945), ncol=4, frameon=False)
    fig.text(.5, .025, 'Actual full IC supports, including ancillas; common physical scale across panels.\n'
             'Existing audited layouts and million-shot experiments. Selection updated 2026-12-07.',
             ha='center', fontsize=10, color='#506070')
    fig.subplots_adjust(top=.87, bottom=.08, hspace=.22, wspace=.06)
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'layouts.{suffix}', dpi=180)
    plt.close(fig)
    assert before == {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
