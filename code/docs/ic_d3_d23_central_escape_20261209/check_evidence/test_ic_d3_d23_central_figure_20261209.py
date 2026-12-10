"""Render central additions only from completed physical acceptance evidence."""
from itertools import combinations
from pathlib import Path
import csv
import shutil

import numpy as np

import test_ic_d3_d23_central_escape_20261209 as central
from test_ic_escape_validation_map_20261208 import hull

ROOT=central.ROOT
OUT=central.OUT


def test_central_results():
    sources={}
    def read(p):
        sources[str(p.relative_to(ROOT))]=central.study.sha(p)
        return central.read(p)
    cases=[];site_rows=[]
    for name,folder in [('previous',central.scale.OUT),('central_four',OUT),('center_single',OUT/'center_single')]:
        lp=folder/'layouts/d3_D23.json';layout=read(lp)
        vp=folder/'validation/d3_D23';ic=read(vp/'ic_million.json');branch=read(vp/'branch_validation.json')
        selected=layout['layout']['selected'];n=len(selected)
        assert ic['completed'] and branch['completed'] and ic['shots']==1_000_000
        assert ic['layout_sha256']==branch['layout_sha256']==central.study.sha(lp)
        assert branch['validated_branches']==n==len(branch['sites'])
        assert all(ic[k] for k in ('noisy_per_wire_trace_equal','projected_detector_DEM_equal',
                                  'no_cross_IC_noise_mechanisms','nearest_neighbor_CX','no_simultaneous_CX_collisions'))
        assert min(central.scale.previous.distance(a,b) for a,b in combinations(selected,2))>=2
        for index,(s,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==index and b['index']==s['index'] and b['passed']
            assert all(b[k] for k in ('projected_full_DEM_equals_single','winner_IC_data_never_reset',
                'no_cross_IC_fault_terms','full_prefix_matches_frozen_IC_run','ideal_256_shots'))
            jp=vp/'jobs'/f"{s['job']:04d}.json";row=read(jp)
            assert central.study.sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
            assert all(row['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
            cp=jp.with_suffix('.stim');sources[str(cp.relative_to(ROOT))]=central.study.sha(cp)
            assert central.study.sha(cp)==b['canonical_circuit_evidence_sha256']
            site_rows.append(dict(layout=name,label=f'N{index}',job=s['job'],origin_xy=s['origin_xy'],turn=s['turn'],
                                  IC_verified=True,direct_Escape_verified=True,new_central_site=index>=20))
        cases.append(dict(name=name,sites=selected,allocation=layout['allocation_xy'],N=n,
            IC_trials=ic['shots'],adaptive_trials=branch['adaptive_trials'],
            accepted_trials=sum(s['accepted_trials'] for s in branch['sites']),
            accepted_errors=sum(s['accepted_errors'] for s in branch['sites']),
            new_sites=n-20,validated_branches=branch['validated_branches']))
    assert cases[1]['sites'][:20]==cases[0]['sites']==cases[2]['sites'][:20]
    assert cases[1]['N']==24 and cases[2]['N']==21
    # Both alternatives fit the same hardware; their central additions overlap.
    assert any(central.scale.previous.distance(cases[2]['sites'][-1],s)<2 for s in cases[1]['sites'][20:])
    for job in (282,430):
        row=read(OUT/f'full_template/probes/{job:04d}.json')
        assert row['passed']
        for key in ('grown','final'):
            assert row['construction'][key]['encoded_qubits']==1
            assert row['construction'][key]['anticommuting_pairs']==0
        assert row['construction']['schedule']==[3,3,2]
        assert row['construction']['three_interfaces']['three_interface_witness_passed']

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    font=Path('/tmp/NanumGothic-Regular.ttf');font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    green='#087f5b'
    def render(panels,filename,titles,subtitle):
        fig,axes=plt.subplots(1,len(panels),figsize=(7.4*len(panels),9),squeeze=False)
        for ax,case,title in zip(axes.flat,panels,titles):
            L=22
            ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],facecolor='#f6f8fa',edgecolor='#667789',lw=1.3))
            points=np.asarray(case['allocation'])-np.array([L,0])
            ax.scatter(*points.T,s=5,c='#ccd4de',linewidths=0)
            for i,s in enumerate(case['sites']):
                pts=np.asarray(s['support_xy'])-np.array([L,0]);new=i>=20
                outline=hull([(x+dx,y+dy) for x,y in pts for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
                ax.add_patch(Polygon(outline,facecolor=green,edgecolor='none',alpha=.28 if new else .13))
                ax.add_patch(Polygon(outline,facecolor='none',edgecolor=green,lw=2.5 if new else .9))
                ax.scatter(*pts.T,s=11 if new else 8,c=green,linewidths=0)
                ax.text(*pts.mean(axis=0),f'N{i}',ha='center',va='center',fontsize=8.5 if new else 8,
                    fontweight='bold',color='white',bbox=dict(boxstyle='round,pad=.15',facecolor=green,edgecolor=green,lw=.5))
            ax.set_title(title,fontsize=18,fontweight='bold',pad=26,color='#233247')
            ax.text(.5,1.01,f"IC와 직접 Escape 검증 {case['N']}/{case['N']}",transform=ax.transAxes,ha='center',fontsize=12,color='#3e4f62')
            ax.set(xlim=(-25,25),ylim=(-25,25),aspect='equal');ax.axis('off')
        fig.text(.5,.975,'d = 3, D = 23 · 중앙 IC와 직접 Escape 검증',ha='center',va='top',fontsize=23,fontweight='bold',color='#233247')
        fig.text(.5,.905,subtitle,ha='center',fontsize=12.5,color='#576678')
        handles=[Line2D([],[],color=green,lw=2,marker='o',label='초록: IC → 그 자리에서 직접 Escape 검증'),
                 Line2D([],[],color=green,lw=3,label='굵은 테두리: 이번에 추가한 중앙 IC')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.875),ncol=2,frameon=False,fontsize=11)
        fig.text(.5,.13,'기존 20개 IC 위치 유지 · 같은 하드웨어 · 기존 측정 구조 · 최종 D=23으로 직접 연결',ha='center',fontsize=11,color='#3e4f62')
        fig.text(.5,.098,'각 배치의 IC 백만 회와 모든 승자 분기 검증. 승자로 선택된 한 곳만 Escape를 수행합니다.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.067,'색 영역은 IC 데이터·보조 큐빗. 회색 외곽선은 최종 surface 데이터 경계입니다.',ha='center',fontsize=10.5,color='#3e4f62')
        fig.text(.5,.036,'Clifford/Y 대체 회로와 기존 단일 오류 기준. 실제 T 상태·완전한 회로 거리 D 인증은 별도입니다.',ha='center',fontsize=10,color='#657487')
        fig.subplots_adjust(left=.015,right=.985,top=.77,bottom=.18,wspace=.04)
        for ext in ('png','svg','pdf'):fig.savefig(OUT/f'{filename}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    render(cases[:2],'central_20_to_24',['기존 배치 · 20곳','중앙 네 곳 추가 · 24곳'],
           'N20–N23을 추가하고 24개 위치 모두 검증했습니다. 90도 회전대칭과 IC 사이 간격을 유지합니다.')
    render([cases[1],cases[2]],'central_alternatives',['중앙 네 곳 · 총 24곳','중심 가까운 한 곳 · 총 21곳'],
           '각각 별도로 검증한 두 배치입니다. 중앙 추가 위치들은 서로 겹치므로 동시에 합치는 배치가 아닙니다.')

    probes=[]
    for sub in ('','extended','template','completion','full_template'):
        for p in sorted((OUT/sub/'probes').glob('*.json')):
            row=read(p)
            assert row['completed']
            probes.append(dict(variant=sub or 'native_15s',job=row['job'],status=row['status'],
                passed=row['passed'],seconds=row['seconds'],error=row.get('error'),
                stages={k:dict(status=v['solver_status'],message=v.get('solver_message'))
                        for k,v in row.get('construction',{}).items() if isinstance(v,dict) and 'solver_status' in v}))
    with (OUT/'sites.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(site_rows[0]));writer.writeheader();writer.writerows(site_rows)
    evidence=OUT/'check_evidence';evidence.mkdir(exist_ok=True)
    for p in sorted((ROOT/'tests').glob('test_ic_d3_d23_*20261209.py')):
        sources[str(p.relative_to(ROOT))]=central.study.sha(p);shutil.copyfile(p,evidence/p.name)
    central.study.atlas.write(OUT/'summary.json',dict(cases=cases,search_attempts=probes,source_sha256=sources,
        all_current_layout_branches_passed=True,main_layout_count=24,main_added_sites=4,
        existing_20_sites_moved=False,hardware_changed=False,new_measurement_family=False,
        state_transport=False,small_L_escape_then_growth=False,unrestricted_capacity_claimed=False,
        literal_center_alternative_separately_validated=True,T_fidelity_or_full_circuit_distance_certified=False))
    report=[
        'D3 / D23: verified central additions (2026-12-09)', '',
        'The central gap can be used. Keep all previous 20 IC sites and add four',
        'central sites (N20-N23, canonical job 282, origin [16,0] and rotations).',
        'All 24 sites pass IC and in-place direct Escape under the existing gates.',
        'The 90-degree symmetry and full IC-support Manhattan gap >=2 remain.', '',
        'A separate 21-site alternative adds job 430 at [20,0], close to the',
        'patch center. It also passes every winner branch. It overlaps central',
        'sites of the 24-site layout and is not a simultaneous 25th site.', '',
        'What changed: select new stabilizer connections within the existing',
        'one/two-ancilla measurement family. Translate compatible connections',
        'from validated job 118, solve the rest at full D23, and audit actual',
        'physical circuits. The local-template search solved the first graft;',
        'using all compatible template checks also solved the third interface.',
        'The old SAT adapter had a 15-second per-call cutoff; the research',
        'adapter uses the requested remaining deadline. No hardware, IC data',
        'reset, transport, post-data cat-verification stage or smaller-L Escape',
        'was added. The existing [3,3,2] measurement-stage schedule remains.', '',
        'Validation: signed X/Y/Z channel, commuting k=1 stages, physical NN',
        'gates, no internal ideal MPP, no winner IC data reset, exhaustive',
        'single-fault misdecoded/undetected/opposite-observable collisions all 0.',
        'Each new layout has 1,000,000 parallel IC trials, every winner branch',
        'with exact projected full-DEM agreement, and 10,000 adaptive trials.', '',
        'Layout  IC sites  Accepted adaptive trials  Accepted logical errors',
    ]
    for c in cases:
        report.append(f"{c['name']:14s} {c['N']:3d} {c['accepted_trials']:8d}/{c['adaptive_trials']} {c['accepted_errors']:6d}")
    report += ['',
        'Noise: independent depolarizing p=1e-4, gap >=20, existing ideal',
        'zero-duration loser reset convention. These are Clifford/Y proxy',
        'results, not actual T-state fidelity or full circuit-distance-D',
        'certification. Finite stochastic errors are distinct from the',
        'exhaustive single-fault acceptance condition. No maximum capacity',
        'claim is made. Earlier evidence and layouts remain untouched.',
        'All work is local; no commit or push.',
    ]
    (OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
