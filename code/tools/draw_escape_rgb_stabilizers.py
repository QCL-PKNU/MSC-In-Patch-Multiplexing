"""Exact RGB/XZ maps of the currently implemented direct-graft branches.

Check supports and colors come from the public circuit's outgoing flows.
Ancilla sites come from the physical candidate, never from polygon centroids.
Native gen SVG support geometry is used, including two-body boundary arcs.
Run the artifact generation via collab.sh check, tests/test_escape_rgb_figure.py.
"""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle
import numpy as np
from scipy.spatial import ConvexHull

import gen
from cultiv.direct_graft_escape import make_direct_graft_escape
from cultiv._construction._direct_graft import load_direct_graft_candidate
from cultiv._construction._interior_three_boundary import load_three_boundary_candidate

# RGB colors use the original project's tile_rgb_color convention.
# Uncolored checks use the lighter grey pair in the supplied reference figure.
PALETTE = {
    'r': {'X': '#801a1a', 'Z': '#ff9999'},
    'g': {'X': '#1a801a', 'Z': '#99ff99'},
    'b': {'X': '#1a1a80', 'Z': '#9999ff'},
    'none': {'X': '#808080', 'Z': '#d9d9d9'},
}
INK = '#172c40'
ORDER = ('edge_graft', 'interior_first', 'interior_three')
LABELS = {
    'edge_graft': '변에서 선택된 IC',
    'interior_first': '내부: 세 번째 접합 전',
    'interior_three': '내부: 세 번째 접합 후',
}


def ordered(qs):
    return sorted(qs, key=lambda q: (q.real, q.imag))


def xy(q):
    # A single rotation/scaling of the drawing, without changing physical sites.
    p = q * (1 - 1j) / 2
    return p.real, p.imag


def serial(qs):
    return [[q.real, q.imag] for q in ordered(qs)]


def load_stages():
    examples = {k: make_direct_graft_escape(kind=k) for k in ('edge', 'interior')}
    edge, _ = load_direct_graft_candidate('edge', halo=True, dsurface=15)
    first, _ = load_direct_graft_candidate('interior', halo=True, dsurface=15)
    third, _, _, certificate = load_three_boundary_candidate(dsurface=15)
    stages = {}
    for name, kind, part, candidate in [
        ('edge_graft', 'edge', 'growth', edge),
        ('interior_first', 'interior', 'growth', first),
        ('interior_three', 'interior', 'third_attachment', third),
    ]:
        chunk = examples[kind].physical_parts[part]
        flow_colors = {}
        for flow in chunk.flows:
            if not flow.end or flow.obs_key is not None:
                continue
            bases = set(flow.end.values())
            assert len(bases) == 1
            basis = next(iter(bases))
            key = basis, frozenset(flow.end.keys())
            labels = [c for c in 'rgb' if 'color=' + c in flow.flags]
            assert len(labels) <= 1
            assert 'basis=' + basis in flow.flags
            value = labels[0] if labels else 'none'
            if key in flow_colors:
                assert flow_colors[key] == value
            flow_colors[key] = value
        expected = {(b, frozenset(qs)) for b, qs in candidate.all_checks}
        assert set(flow_colors) == expected
        records = []
        for tile in candidate.fixed.tiles:
            if not tile.data_set:
                continue
            color = flow_colors[tile.basis, tile.data_set]
            for c in 'rgb':
                if 'color=' + c in tile.flags:
                    assert c == color
            records.append(dict(tile=tile, color=color, source='fixed',
                                ancillas=() if tile.measure_qubit is None else (tile.measure_qubit,)))
        for seam in candidate.added:
            color = flow_colors[seam.basis, seam.data]
            tile = gen.Tile(bases=seam.basis, data_qubits=ordered(seam.data),
                            measure_qubit=seam.ancillas[0],
                            flags=() if color == 'none' else {'color=' + color})
            records.append(dict(tile=tile, color=color, source='added', ancillas=seam.ancillas))
        assert {(r['tile'].basis, r['tile'].data_set) for r in records} == expected
        assert len(records) == len(expected)
        physical = set(candidate.fixed.used_set) | set(candidate.data)
        for r in records:
            physical.update(r['ancillas'])
        assert physical <= set(chunk.q2i)
        # Every degree-three data incidence has the actual three distinct colors.
        for basis in 'XZ':
            for q in candidate.data:
                touching = [r for r in records if r['tile'].basis == basis and q in r['tile'].data_set]
                assert len(touching) <= 3
                if len(touching) == 3:
                    assert {r['color'] for r in touching} == set('rgb')
        records.sort(key=lambda r: (r['tile'].basis, serial(r['tile'].data_set)))
        for i, r in enumerate(records):
            r['id'] = f'{name}-{i:03}'
        stages[name] = dict(records=records, physical=physical, data=set(candidate.data),
                            seed=set(candidate.initial.data_set), part=part, kind=kind,
                            origin=examples[kind].frame.origin)
    third_check = frozenset([9+1j, 10+1j, 10+3j, 11+2j, 8+2j, 9+3j])
    assert any(r['tile'].basis == 'Z' and r['tile'].data_set == third_check and r['color'] == 'g'
               for r in stages['interior_three']['records'])
    assert not any(r['tile'].basis == 'Z' and r['tile'].data_set == third_check
                   for r in stages['interior_first']['records'])
    assert stages['interior_first']['seed'] == stages['interior_three']['seed']
    assert certificate['three_interface_witness_passed']
    return stages


def native_path_to_mpl(path):
    """Convert only M/L/C and circular relative arcs emitted by gen's helper.

    The arcs are kept as cubic Beziers at <=90 degrees per segment. This is
    the standard rendering approximation of a circle, not a support change.
    """
    tokens = re.findall(r'[MLCa]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', path)
    i = 0
    points, codes = [], []
    p = 0j
    start = None
    while i < len(tokens):
        command = tokens[i]
        i += 1
        n = {'M': 2, 'L': 2, 'C': 6, 'a': 7}[command]
        v = list(map(float, tokens[i:i+n]))
        i += n
        if command in ('M', 'L'):
            p = complex(*v)
            points.append((p.real, p.imag))
            codes.append(MplPath.MOVETO if command == 'M' else MplPath.LINETO)
            if start is None:
                start = p
        elif command == 'C':
            for j in range(0, 6, 2):
                points.append((v[j], v[j+1]))
                codes.append(MplPath.CURVE4)
            p = complex(v[4], v[5])
        else:
            rx, ry, rotation, large, sweep, dx, dy = v
            assert rx == ry and rotation == 0 and large == 0 and sweep == 0
            end = p + complex(dx, dy)
            delta = end - p
            radius = max(rx, abs(delta)/2)
            h = math.sqrt(max(0, radius**2 - abs(delta)**2/4))
            center = (p + end)/2 - delta*1j/abs(delta)*h
            a = math.atan2((p-center).imag, (p-center).real)
            b = math.atan2((end-center).imag, (end-center).real)
            angle = (b-a) % (2*math.pi) - 2*math.pi
            count = max(1, math.ceil(abs(angle)/(math.pi/2)))
            for j in range(count):
                t0, t1 = a+angle*j/count, a+angle*(j+1)/count
                e0 = complex(math.cos(t0), math.sin(t0))
                e1 = complex(math.cos(t1), math.sin(t1))
                k = 4/3*math.tan((t1-t0)/4)
                for z in (center+radius*(e0+1j*k*e0),
                          center+radius*(e1-1j*k*e1), center+radius*e1):
                    points.append((z.real, z.imag))
                    codes.append(MplPath.CURVE4)
            p = end
    points.append((start.real, start.imag))
    codes.append(MplPath.CLOSEPOLY)
    return MplPath(points, codes)


def contraction(record, records):
    tile = record['tile']
    if len(tile.data_set) <= 2:
        return None
    others = [r['tile'] for r in records if r is not record and (
        tile.data_set < r['tile'].data_set or
        (tile.data_set == r['tile'].data_set and tile.basis == 'X' and r['tile'].basis == 'Z'))]
    if not others:
        return None
    other = max(others, key=lambda t: len(t.data_set))
    return sum(other.data_set)/len(other.data_set)


def draw_map(ax, stage, *, zoom=False, basis=None, mark_seed=True):
    records = stage['records']
    visible = [r for r in records if basis is None or r['tile'].basis == basis]
    # Larger supports first; Z backgrounds before X insets of the same support.
    visible = sorted(visible, key=lambda r: (-len(r['tile'].data_set), r['tile'].basis == 'X'))
    for r in visible:
        tile = r['tile']
        # gen's boundary arcs use SVG radius=1 with pixel-scale endpoints;
        # SVG then expands the radius to a semicircle. Preserve that convention
        # by rendering at 100 drawing units, then changing back to lattice units.
        path = gen.svg_path_directions_for_tile(
            tile=tile, draw_coord=lambda q: q*(1-1j)/2*100,
            contract_towards=contraction(r, records) if basis is None else None)
        native = native_path_to_mpl(path)
        geometry = MplPath(native.vertices/100, native.codes)
        patch = PathPatch(geometry,
                          facecolor=PALETTE[r['color']][tile.basis],
                          edgecolor='none', lw=0, zorder=2)
        patch.set_gid(r['id'])
        ax.add_patch(patch)
    p = np.array([xy(q) for q in ordered(stage['physical'])])
    # Reference style: dark blue rim with black core for all physical sites.
    ax.scatter(*p.T, s=15 if zoom else 9, c='#041019',
               edgecolors='#075079', linewidths=1 if zoom else .8, zorder=6)
    seed = np.array([xy(q) for q in ordered(stage['seed'])])
    if mark_seed:
        hull = seed[ConvexHull(seed).vertices]
        hull = np.vstack([hull, hull[0]])
        ax.plot(*hull.T, color='#18222c', lw=1.2 if zoom else .9,
                linestyle=(0, (3, 3)), zorder=7)
    ax.set_aspect('equal')
    if zoom:
        # Same scale across all detail panels. Includes the whole original IC.
        center = seed.mean(axis=0)
        ax.set_xlim(center[0]-4.1, center[0]+4.1)
        ax.set_ylim(center[1]+4.1, center[1]-4.1)
    else:
        ax.set_xlim(-1.3, 15.3)
        ax.set_ylim(1.3, -15.3)
    ax.axis('off')


def label(fig, x, y, text, size=13, **kw):
    return fig.text(x, y, text, fontsize=size, color=INK, va='center', **kw)


def legend(fig, y=.10):
    for i, (color, title) in enumerate([('r','Red'), ('g','Green'), ('b','Blue'), ('none','RGB 미지정')]):
        x = .06 + i*.225
        for j, basis in enumerate('XZ'):
            fig.add_artist(Rectangle((x+j*.037, y-.01), .029, .021,
                transform=fig.transFigure, facecolor=PALETTE[color][basis], edgecolor='none'))
        label(fig, x+.081, y, title, size=11)
    label(fig, .06, y-.035, '진한색 = X stabilizer     연한색 = Z stabilizer     검정 점선 = 원래 IC 데이터 영역',
          size=11)


def save(fig, out, stem):
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(out/f'{stem}.{ext}', dpi=180, facecolor='white')
    plt.close(fig)


def overview(stages, out):
    fig = plt.figure(figsize=(17.5, 10.7), facecolor='white')
    label(fig, .045, .964, '변·내부 IC의 grafted code', size=23, weight='bold')
    label(fig, .045, .928, '현재 구현: d1=3, D=15  ·  선택된 IC의 원래 위치에서 grafting  ·  ablation 전', size=12)
    for x, name, desc in [
        (.035, 'edge_graft', '변에서 공통 패치로 직접 접합'),
        (.525, 'interior_three', '두 면 접합 후, 세 번째 면까지 추가한 상태'),
    ]:
        label(fig, x+.22, .878, LABELS[name], size=17, ha='center', weight='bold')
        label(fig, x+.22, .847, desc, size=11, ha='center')
        ax = fig.add_axes([x, .165, .44, .67])
        draw_map(ax, stages[name])
    legend(fig, .105)
    label(fig, .06, .027, '각 패널은 서로 다른 선택 결과입니다. 면은 stabilizer의 데이터 지지영역이며, 선은 CNOT 연결선이 아닙니다.', size=10)
    save(fig, out, 'edge_interior_rgb_grafted')


def detail(stages, out):
    fig = plt.figure(figsize=(18, 8.5), facecolor='white')
    label(fig, .04, .955, '접합부 확대: 실제 RGB 색상과 X/Z 체크', size=22, weight='bold')
    label(fig, .04, .91, '내부의 두 패널은 동일한 IC 위치·동일한 축척입니다. 녹색 Z 체크가 세 번째 접합에서 확장됩니다.', size=12)
    for x, name in zip((.025, .353, .681), ORDER):
        label(fig, x+.145, .848, LABELS[name], size=15, ha='center', weight='bold')
        ax = fig.add_axes([x, .19, .30, .62])
        draw_map(ax, stages[name], zoom=True)
    legend(fig, .113)
    label(fig, .06, .03, '같은 데이터에 겹친 X/Z 체크는 원본 도식처럼 안쪽·바깥쪽 면으로 표시했습니다. 단일/두 큐비트 체크도 생략하지 않았습니다.', size=10)
    save(fig, out, 'edge_interior_rgb_detail')


def separate_bases(stages, out):
    fig = plt.figure(figsize=(14, 14), facecolor='white')
    label(fig, .04, .968, '겹침 없이 보기: X와 Z를 분리한 접합부', size=22, weight='bold')
    label(fig, .04, .936, '동일한 실제 체크를 기저별로 표시  ·  RGB 색상은 회로의 color flag와 일치', size=12)
    for row, name in enumerate(('edge_graft', 'interior_three')):
        for col, basis in enumerate('XZ'):
            x = .04 + col*.49
            y = .49 - row*.40
            label(fig, x+.22, y+.405, LABELS[name]+' / '+basis, size=16, ha='center', weight='bold')
            ax = fig.add_axes([x, y, .43, .38])
            draw_map(ax, stages[name], zoom=True, basis=basis)
    label(fig, .06, .044, '검정 점선은 IC의 원래 데이터 영역입니다. 점에는 데이터·측정 보조 큐비트가 모두 포함됩니다.', size=11)
    save(fig, out, 'edge_interior_rgb_separate_xz')


def build(out, font):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': False, 'pdf.fonttype': 42, 'svg.fonttype': 'path'})
    stages = load_stages()
    overview(stages, out)
    detail(stages, out)
    separate_bases(stages, out)
    source_paths = [
        'code/tools/draw_escape_rgb_stabilizers.py',
        'code/src/cultiv/direct_graft_escape.py',
        'code/src/cultiv/_construction/_staged_three_boundary.py',
        'code/src/cultiv/_construction/_direct_graft.py',
        'code/src/cultiv/_construction/_interior_three_boundary.py',
        'code/src/cultiv/_construction/_anchored_matchable.py',
        'code/src/cultiv/_construction/_three_boundary_recipe.json',
        'code/src/cultiv/_construction/_direct_graft_halo_recipes.json',
        'code/src/gen/_viz_patch_svg.py',
    ]
    root = Path(__file__).resolve().parents[2]
    data = dict(
        dcolor=3, target_size=15, quarter_turns=0, stage='grafted, before ablation',
        color_source='outgoing stabilizer flows of the public connected circuit; no independent recoloring',
        palette=PALETTE, coordinate_transform='u=(x+y)/2, v=(y-x)/2; display y points down',
        scientific_circuits_changed=False, source_sha256={
            p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in source_paths},
        stages={})
    for name, stage in stages.items():
        counts = Counter((r['color'], r['tile'].basis) for r in stage['records'])
        data['stages'][name] = dict(
            physical_part=stage['part'], origin=serial([stage['origin']])[0],
            seed=serial(stage['seed']), physical_qubits=serial(stage['physical']),
            counts={c+'_'+b: n for (c,b), n in sorted(counts.items())},
            checks=[dict(id=r['id'], basis=r['tile'].basis, color=r['color'],
                         fill=PALETTE[r['color']][r['tile'].basis],
                         data=serial(r['tile'].data_set), ancillas=serial(r['ancillas']),
                         source=r['source']) for r in stage['records']])
    (out/'rgb_stabilizer_data.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    (out/'README.txt').write_text(
        '현재 구현된 변·내부 Escape의 ablation 전 RGB stabilizer 도식\n'
        'd1=3, 공통 목표 패치 크기 D=15, quarter_turns=0.\n'
        'edge_interior_rgb_grafted: 두 선택 결과의 전체 패치.\n'
        'edge_interior_rgb_detail: 변 / 내부 첫 접합 / 내부 세 번째 접합 후 확대.\n'
        'edge_interior_rgb_separate_xz: 겹침을 제거하기 위해 X와 Z를 분리.\n'
        'RGB는 실제 public circuit의 outgoing flow color flag에서 추출했다.\n'
        '진한색 X, 연한색 Z. RGB flag가 없는 체크는 회색이다.\n'
        '원본 RGB 팔레트는 tile_rgb_color를 따른다. 회색은 첨부 그림처럼 명도를 높였다.\n'
        '모든 후보 stabilizer의 basis/support/color를 실제 회로와 대조했다.\n'
        '점은 실제 데이터 및 측정 보조 큐비트이며, 중복 ancilla는 한 번만 그렸다.\n'
        '면의 경계는 CNOT 연결선이 아니다. 두 ancilla 체크도 데이터 지지영역 하나로 그렸다.\n'
        '서로 겹치는 면의 안쪽 축소는 원본 gen 도식의 표현 관례이며 물리 이동이 아니다.\n'
        'X/Z 분리 도식에는 안쪽 축소를 적용하지 않았다. 작은 1/2-body 체크도 보존했다.\n'
        '이 그림은 구현의 시각화이다. 새 회로 거리 또는 논리 오류율 검증이 아니다.\n',
        encoding='utf-8')
    return data

