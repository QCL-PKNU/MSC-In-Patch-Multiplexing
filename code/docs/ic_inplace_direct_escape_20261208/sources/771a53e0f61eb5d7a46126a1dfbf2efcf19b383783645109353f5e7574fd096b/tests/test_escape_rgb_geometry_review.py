"""Diagnose the discrepancy between the supplied corner style and current grafts.

Read-only circuit review: original corner and both public branches are displayed
with exactly the same plotting code and scale. No scientific layout is changed.
"""
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import gen
from cultiv._construction._anchored_graft import _add, _reduce
from cultiv._construction._color_code import make_color_code
from cultiv._construction._escape_stage import make_hybrid_color_surface_code
from cultiv._construction._surface_code import make_surface_code


def test_review_rgb_geometry():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        'rgb_review', root/'code/tools/draw_escape_rgb_stabilizers.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.font_manager.fontManager.addfont('/tmp/NanumGothic-Regular.ttf')
    m.plt.rcParams.update({'font.family': 'NanumGothic', 'axes.unicode_minus': False,
                          'pdf.fonttype': 42, 'svg.fonttype': 'path'})
    stages = m.load_stages()
    original = make_hybrid_color_surface_code(dcolor=3, dsurface=15, obs_location='right')
    seed = make_color_code(3, obs_location='all')
    records = []
    for i, tile in enumerate(original.tiles):
        if not tile.data_set:
            continue
        color = next((c for c in 'rgb' if 'color='+c in tile.flags), 'none')
        records.append(dict(tile=tile, color=color, source='reference',
                            ancillas=(tile.measure_qubit,), id=f'reference-{i}'))
    stages['reference_corner'] = dict(records=records, physical=original.used_set,
                                      data=original.data_set, seed=seed.data_set)
    out = root/'code/docs/figures/escape_rgb_20261125/review'
    out.mkdir(exist_ok=True)
    names = ('reference_corner', 'edge_graft', 'interior_three')
    target = make_surface_code(15, 15)
    report = {}
    for name in names:
        stage = stages[name]
        rs = stage['records']
        keys = {(r['tile'].basis, r['tile'].data_set) for r in rs}
        all_q = set(target.data_set) | stage['data']
        qi = {q:i for i,q in enumerate(m.ordered(all_q))}
        pivots = {b:{} for b in 'XZ'}
        for b, support in keys:
            _add(sum(1<<qi[q] for q in support), pivots[b])
        absent, absent_from_span = [], []
        for t in target.tiles:
            if (t.basis,t.data_set) not in keys:
                absent.append(t)
                if _reduce(sum(1<<qi[q] for q in t.data_set), pivots[t.basis]):
                    absent_from_span.append(t)
        single = [r for r in rs if len(r['tile'].data_set)==1]
        # The main overview is not clipping away the blank area's checks.
        outside = [q for q in stage['physical']
                   if not (-1.3<=m.xy(q)[0]<=15.3 and -15.3<=m.xy(q)[1]<=1.3)]
        assert not outside
        counts = Counter(len(r['tile'].data_set) for r in rs)
        report[name] = dict(
            checks=len(rs), weight_histogram=dict(sorted(counts.items())),
            target_surface_checks=len(target.tiles),
            target_checks_not_measured_as_individual_checks=len(absent),
            target_checks_not_in_stabilizer_span=len(absent_from_span),
            single_qubit_checks=[dict(basis=r['tile'].basis,
                                      data=m.serial(r['tile'].data_set)) for r in single],
            clipped_physical_sites=m.serial(outside),
            absent_from_span=[dict(basis=t.basis,data=m.serial(t.data_set))
                              for t in absent_from_span])
        # Export a direct native gen rendering, without the matplotlib converter.
        tiles = [r['tile'].with_edits(flags=() if r['color']=='none'
                                    else {'color='+r['color']}) for r in rs]
        patch = gen.Patch(tiles).with_transformed_coords(lambda q:q*(1-1j))
        patch.write_svg(out/(name+'_native.svg'), show_measure_qubits=True,
                        show_data_qubits=True, show_coords=False,
                        tile_color_func=lambda t:m.PALETTE[next(
                            (c for c in 'rgb' if 'color='+c in t.flags),'none')][t.basis])
    # A source-faithful example of the actual source of a white region:
    # a regular target Z plaquette absent even from the generated stabilizer span.
    assert report['reference_corner']['weight_histogram'].get(1,0)==0
    assert report['edge_graft']['weight_histogram'].get(1,0)>0
    assert report['interior_three']['target_checks_not_in_stabilizer_span']>0
    fig = m.plt.figure(figsize=(19,8.7), facecolor='white')
    m.label(fig,.035,.958,'같은 그리기 코드로 비교: 원본 코너 / 현재 변 / 현재 내부',
            size=21,weight='bold')
    m.label(fig,.035,.917,'모두 d1=3, D=15 · ablation 전 · 동일 축척',size=12)
    labels=('원본 Gidney 코너 구조','현재 변 구현','현재 내부 구현')
    for x,name,title in zip((.02,.35,.68),names,labels):
        m.label(fig,x+.145,.855,title,size=15,weight='bold',ha='center')
        ax=fig.add_axes([x,.16,.30,.66])
        m.draw_map(ax,stages[name])
        count=report[name]['weight_histogram'].get(1,0)
        m.label(fig,x+.145,.153,f'1큐비트 체크: {count}개',size=12,ha='center')
    m.legend(fig,.09)
    m.save(fig,out,'same_renderer_comparison')
    report['conclusion'] = (
        'The white-region discrepancy is present in the actual check sets. '
        'Original corner uses no weight-one checks; edge/interior use replacement '
        'checks in corridors extending towards the common boundary. '
        'Membership tests distinguish omitted generators from actual stabilizer-span changes. '
        'This does not, by itself, invalidate previous channel/decoder tests or prove a circuit-distance claim.')
    (out/'geometry_review.json').write_text(json.dumps(report,indent=2)+'\n')
    evidence=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (evidence/'geometry_review.json').write_text(json.dumps(report,indent=2)+'\n')

