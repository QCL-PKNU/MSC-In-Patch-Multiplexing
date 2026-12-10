"""Render reconciled old/new layouts; green requires full saved audit evidence."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import test_ic_d3_d15_spaced_escape_20261209 as spaced
from test_ic_escape_validation_map_20261208 import hull

ROOT = spaced.ROOT
OUT = spaced.OUT
GREEN = '#087f5b'
ORANGE = '#bd6a17'


def test_render_verified_spaced_layouts():
    sources = {}
    def record(path):
        sources[str(path.relative_to(ROOT))]=spaced.study.sha(path)
        return path
    def read(path):
        return spaced.read(record(path))
    old = read(ROOT/'code/docs/ic_edge_first_layout_20261207/d3_D15.json')
    scope = read(ROOT/'code/docs/ic_escape_scope_audit_20261208/manifest.json')
    rows_path = record(ROOT/'code/docs/ic_escape_scope_audit_20261208/sites.csv')
    with rows_path.open() as f:
        old_rows = [r for r in csv.DictReader(f) if r['d']=='3' and r['D']=='15']
    old_sites = []
    for n,(s,r) in enumerate(zip(old['layout']['selected'],old_rows)):
        assert int(r['site'])==n and int(r['index'])==s['index']
        verified = r['direct_in_place_to_D']=='True'
        if verified:
            p=ROOT/r['job_evidence'];j=read(p)
            assert spaced.study.sha(p)==scope['source_sha256'][r['job_evidence']]
            assert j['passed'] and j['audit']['complete_channel']['quantum_channel_preserved']
            assert all(j['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
            p=record(ROOT/r['canonical_circuit'])
            assert spaced.study.sha(p)==scope['source_sha256'][r['canonical_circuit']]
        old_sites.append(dict(s,label=str(n),verified=verified))
    assert len(old_sites)==21 and sum(s['verified'] for s in old_sites)==8
    cases = [dict(title='기존 촘촘한 배치',subtitle='21자리 · 검증 8 · 미검증 13',sites=old_sites,
                  allocation_xy=old['allocation_xy'],note='기존 번호 유지 · 변 방향 간격 3칸')]
    summaries = []
    # Prefer the mixed layout in the main two-panel comparison.
    for folder,prefix,title,note in [
        (OUT/'mixed','N','간격을 둔 대안 배치','코너 4 · 변 4 · 내부 4  |  N은 새 위치 번호'),
        (OUT,'E','변을 우선한 대안 배치','코너 4 · 변 8  |  E는 별도 대안의 위치 번호')]:
        layout_path = folder/'layouts/d3_D15.json'
        layout = read(layout_path)
        branch = read(folder/'validation/d3_D15/branch_validation.json')
        ic = read(folder/'validation/d3_D15/ic_million.json')
        assert branch['completed'] and ic['completed'] and ic['shots']==1_000_000
        assert branch['layout_sha256']==ic['layout_sha256']==spaced.study.sha(layout_path)
        assert branch['all_sites_escape_validated'] and branch['unresolved_branches']==0
        assert ic['noisy_per_wire_trace_equal'] and ic['no_cross_IC_noise_mechanisms']
        assert ic['nearest_neighbor_CX'] and ic['no_simultaneous_CX_collisions']
        assert layout['minimum_support_manhattan_distance']>=2
        selected = layout['layout']['selected'];sites=[]
        for n,(site,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==n and b['index']==site['index'] and b['passed']
            assert b['projected_full_DEM_equals_single'] and b['winner_IC_data_never_reset']
            assert b['no_cross_IC_fault_terms'] and b['full_prefix_matches_frozen_IC_run']
            jp=folder/'validation/d3_D15/jobs'/f"{site['job']:04d}.json"
            j=read(jp)
            assert spaced.study.sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            assert j['passed'] and j['audit']['complete_channel']['quantum_channel_preserved']
            assert all(j['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
            assert spaced.study.sha(record(jp.with_suffix('.stim')))==b['canonical_circuit_evidence_sha256']
            sites.append(dict(site,label=f'{prefix}{n}',verified=True))
        cases.append(dict(title=title,subtitle=f'{len(sites)}자리 · 검증 {len(sites)} · 미검증 0',
                          sites=sites,allocation_xy=layout['allocation_xy'],note=note))
        summaries.append(dict(variant=prefix,positions=len(sites),verified=len(sites),pending=0,
                              IC_shots=ic['shots'],branch_trials=branch['adaptive_trials'],
                              minimum_IC_support_distance=layout['minimum_support_manhattan_distance'],
                              counts={k:layout['layout'].get(k,0) for k in ('corner','edge','interior')},
                              selected=sites))
    assert next(s for s in cases[1]['sites'] if s['label']=='N4')['origin_xy']==[8,6]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    font=Path('/tmp/NanumGothic-Regular.ttf')
    assert font.exists()
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})

    def render(panels,name):
        fig,axes=plt.subplots(1,len(panels),figsize=(7.2*len(panels),9.0),squeeze=False)
        for ax,case in zip(axes.flat,panels):
            ax.add_patch(Polygon([[-14,0],[0,-14],[14,0],[0,14]],facecolor='#f6f8fa',
                                  edgecolor='#667789',linewidth=1.3,zorder=0))
            hardware=np.array(case['allocation_xy'])-np.array([14,0])
            ax.scatter(*hardware.T,s=7,c='#cbd4dd',linewidths=0,zorder=1)
            for s in case['sites']:
                points=np.array(s['support_xy'])-np.array([14,0])
                color=GREEN if s['verified'] else ORANGE
                outline=hull([(x+dx,y+dy) for x,y in points for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
                ax.add_patch(Polygon(outline,facecolor=color,edgecolor='none',alpha=.17 if s['verified'] else .08,zorder=2))
                ax.add_patch(Polygon(outline,facecolor='none',edgecolor=color,
                    linewidth=1.2,linestyle='-' if s['verified'] else (0,(3,2)),zorder=3))
                ax.scatter(*points.T,s=12,c=color,linewidths=0,zorder=4)
                ax.text(*points.mean(axis=0),s['label'],ha='center',va='center',fontsize=9,fontweight='bold',
                    color='white' if s['verified'] else '#8c4b0c',zorder=6,
                    bbox=dict(boxstyle='round,pad=.20',facecolor=color if s['verified'] else 'white',edgecolor=color,linewidth=.65))
            ax.set_title(case['title'],fontsize=19,fontweight='bold',color='#233247',pad=35)
            ax.text(.5,1.015,case['subtitle'],transform=ax.transAxes,ha='center',fontsize=12,color='#3e4f62')
            ax.text(.5,-.035,case['note'],transform=ax.transAxes,ha='center',fontsize=11,color='#3e4f62')
            ax.set(xlim=(-16.7,16.7),ylim=(-16.7,16.7),aspect='equal')
            ax.axis('off')
        fig.text(.5,.980,'간격을 둔 IC 배치와 직접 Escape 검증',ha='center',va='top',fontsize=23,fontweight='bold',color='#233247')
        fig.text(.5,.910,'d = 3  ·  D = 15  |  같은 최종 패치 · 같은 할당 하드웨어',ha='center',va='center',fontsize=13,color='#576678')
        handles=[Line2D([],[],c=GREEN,marker='o',lw=2,label='초록: IC → 직접 Escape 검증'),
                 Line2D([],[],c=ORANGE,marker='o',linestyle='--',label='주황: 직접 Escape 미검증'),
                 Line2D([],[],c='#667789',lw=1.3,label='최종 surface 데이터 외곽선')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=3,frameon=False,fontsize=11.5)
        fig.text(.5,.126,'대안: 서로 다른 IC의 데이터·보조 큐빗 사이에 최소 한 격자칸을 비움. 코너의 기존 돌출은 유지.',ha='center',fontsize=11,color='#3e4f62')
        fig.text(.5,.098,'각 패널은 별도의 동시 IC 배치. 색 영역은 IC 시작 위치이며, 빈 공간은 불가능 판정이 아닙니다.',ha='center',fontsize=11,color='#3e4f62')
        fig.text(.5,.070,'직접 Escape: 상태 이동·작은 패치 Escape 후 확장 없이 고정 D=15에 연결. 탈락 IC를 초기화한 뒤 승자 하나만 Escape.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.042,'초록은 Clifford/Y 대체 회로의 검증 범위: X/Y/Z 상태 보존·단일 오류·모든 승자 분기. 실제 T 상태·회로 거리 D 인증은 별도.',ha='center',fontsize=10,color='#657487')
        fig.text(.5,.016,'12는 이번 간격·회전대칭·검증된 후보군 조건의 결과이며, 모든 가능한 배치의 최대값은 아닙니다.',ha='center',fontsize=10,color='#657487')
        fig.subplots_adjust(left=.02,right=.98,top=.755,bottom=.19,wspace=.07)
        for ext in ('png','pdf','svg'):
            fig.savefig(OUT/f'{name}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    render(cases[:2],'comparison_mixed')
    render([cases[0],cases[2]],'comparison_edges')
    render(cases,'comparison_all')
    record(Path(__file__))
    manifest=dict(scope='Newly audited alternative spaced layouts; historical 21-site contract remains unchanged.',
        old_layout=dict(N=21,verified=8,pending=13),variants=summaries,
        old_site_11_origin=[7,5],new_N4_origin=[8,6],
        old_layout_coverage_changed=False,new_hardware=False,new_measurement_structure=False,
        arbitrary_T_or_full_circuit_distance_claim=False,source_sha256=sources,
        figures_sha256={p.name:spaced.study.sha(p) for p in sorted(OUT.glob('comparison_*.*'))})
    spaced.study.atlas.write(OUT/'figure_manifest.json',manifest)
