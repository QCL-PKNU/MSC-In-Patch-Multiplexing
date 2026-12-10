"""Evidence-checked figures and quantitative d5 layout report."""
from itertools import combinations
from pathlib import Path
import csv
import json
import shutil
import numpy as np
import stim
import test_ic_d5_spaced_scale_20261209 as main
from test_ic_escape_validation_map_20261208 import hull
from cultiv._construction._surface_code import make_surface_code
ROOT=main.ROOT
OUT=main.OUT

def test_report_and_figures():
    sources={};cases=[];site_rows=[]
    def read(p):
        sources[str(p.relative_to(ROOT))]=main.study.sha(p)
        return main.read(p)
    for sub,D,name in [('',15,'C4_D15'),('',19,'C4_edge_D19'),('',23,'C4_mixed_D23'),
        ('alternatives',15,'off_center_D15'),('alternatives',19,'C4_inner_D19'),
        ('center',15,'center_D15'),('sixteen',23,'sixteen_D23')]:
        folder=OUT/sub;lp=folder/f'layouts/d5_D{D}.json';layout=read(lp)
        main.check_hashes(layout['source_sha256'])
        vp=folder/f'validation/d5_D{D}';ic=read(vp/'ic_million.json');branch=read(vp/'branch_validation.json')
        assert ic['completed'] and branch['completed']
        assert ic['layout_sha256']==branch['layout_sha256']==main.study.sha(lp)
        assert ic['shots']==1_000_000 and branch['adaptive_trials']==10_000
        for key in ('noisy_per_wire_trace_equal','projected_detector_DEM_equal','no_cross_IC_noise_mechanisms',
            'nearest_neighbor_CX','no_simultaneous_CX_collisions'):assert ic[key]
        selected=layout['layout']['selected'];N=len(selected)
        assert len(branch['sites'])==N
        gap=min(main.previous.distance(a,b) for a,b in combinations(selected,2));assert gap>=2
        green=[];faults={}
        for index,(s,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==index and b['index']==s['index']
            seed={complex(*s['origin_xy'])+1j**s['turn']*q for q in main.study.atlas.cmp.footprint(3)}
            seed_location=main.study.atlas.location(seed,D)
            assert seed_location==s['location_class']
            jp=vp/'jobs'/f"{s['job']:04d}.json";row=read(jp)
            assert main.study.sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
            if b['passed']:
                assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
                for key in ('projected_full_DEM_equals_single','winner_IC_data_never_reset',
                    'no_cross_IC_fault_terms','full_prefix_matches_frozen_IC_run','ideal_256_shots'):assert b[key]
                fault=row['audit']['single_faults'];faults[s['job']]=fault
                assert all(fault[k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
                cp=jp.with_suffix('.stim');sources[str(cp.relative_to(ROOT))]=main.study.sha(cp)
                assert main.study.sha(cp)==b['canonical_circuit_evidence_sha256']
                circuit=stim.Circuit(cp.read_text())
                assert main.study.atlas.cmp.digest(circuit)==row['circuit_sha256']
                used={complex(*q[:2]) for q in circuit.get_final_qubit_coordinates().values()}
                placed={(D-1)+1j**s['turn']*(q-(D-1)) for q in used}
                assert not s['reflected']
                assert placed<=main.study.allocation(D)
                if s['job']!=1:assert placed<=make_surface_code(D,D).used_set
            green.append(b['passed'])
            site_rows.append(dict(layout=name,d=5,D=D,label=f'N{index}',job=s['job'],origin_xy=s['origin_xy'],
                turn=s['turn'],location_class=s['location_class'],IC_verified=True,direct_Escape_verified=b['passed']))
        trialpath=vp/'branch_trials.npz';sources[str(trialpath.relative_to(ROOT))]=main.study.sha(trialpath)
        assert main.study.sha(trialpath)==branch['trials_sha256']
        with np.load(trialpath) as trials:
            absent=trials['winners']<0
            assert int(absent.sum())==branch['no_passing_IC']
            assert np.array_equal(absent,~trials['passes'].any(axis=0))
            assert not trials['tested'][absent].any() and not trials['kept'][absent].any()
        assert sum(green)==branch['validated_branches']
        cases.append(dict(name=name,D=D,N=N,sites=selected,allocation=layout['allocation_xy'],green=green,
            corner=layout['layout']['corner'],edge=layout['layout']['edge'],interior=layout['layout']['interior'],
            full_C4_symmetry=name not in ('center_D15','off_center_D15'),minimum_support_distance=gap,
            validated_branches=sum(green),unresolved_branches=N-sum(green),
            IC_trials=ic['shots'],IC_active_qubits=ic['active_qubits'],IC_individual_acceptance=ic['individual_acceptance'],
            IC_any_pass=ic['at_least_one_passed'],adaptive_trials=branch['adaptive_trials'],
            adaptive_no_passing_IC=branch['no_passing_IC'],unresolved_winner_trials=branch['trials_with_unresolved_winner'],
            accepted_trials=sum(s.get('accepted_trials',0) for s in branch['sites']),
            accepted_errors=sum(s.get('accepted_errors',0) for s in branch['sites']),
            whole_layout_acceptance=(sum(s.get('accepted_trials',0) for s in branch['sites'])/branch['adaptive_trials'] if all(green) else None),
            canonical_single_faults=faults,layout_path=str(lp.relative_to(ROOT))))
    byname={r['name']:r for r in cases}
    primary=[byname['center_D15'],byname['C4_edge_D19'],
        byname['sixteen_D23'] if byname['sixteen_D23']['unresolved_branches']==0 else byname['C4_mixed_D23']]
    assert all(c['unresolved_branches']==0 for c in primary)
    geometry=[read(OUT/f'exploration/d5_D{D}.json') for D in (15,19,23)]
    probes=[]
    for pattern in ('probes/d5*/*.json','templates/*/d5*/*.json'):
        for p in sorted(OUT.glob(pattern)):
            row=read(p);assert row['completed']
            probes.append(dict(path=str(p.relative_to(ROOT)),D=row['D'],job=row['job'],passed=row['passed'],
                status=row['status'],error=row.get('error'),seconds=row['seconds'],
                searches={k:v for k,v in row.get('construction',{}).items() if k.endswith('search')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    font=Path('/tmp/NanumGothic-Regular.ttf');font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    green='#087f5b';orange='#e98b19'
    def render(panels,filename,title,subtitle):
        fig,axes=plt.subplots(1,len(panels),figsize=(7.2*len(panels),9),squeeze=False)
        for ax,c in zip(axes.flat,panels):
            D=c['D'];L=D-1;target=make_surface_code(D,D)
            ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],facecolor='#f8fafc',edgecolor='#65758a',lw=1.3))
            for t in target.tiles:
                pts=np.asarray([[q.real-L,q.imag] for q in t.data_set])
                if len(pts)>=3:ax.add_patch(Polygon(hull(pts),facecolor='#6c94ba' if t.basis=='X' else '#e7a5a5',edgecolor='none',alpha=.09))
            points=np.asarray(c['allocation'])-np.array([L,0]);ax.scatter(*points.T,s=4,c='#cdd5df',linewidths=0)
            for i,(s,passed) in enumerate(zip(c['sites'],c['green'])):
                pts=np.asarray(s['support_xy'])-np.array([L,0]);color=green if passed else orange
                outline=hull([(x+dx,y+dy) for x,y in pts for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
                ax.add_patch(Polygon(outline,facecolor=color,edgecolor='none',alpha=.18))
                ax.add_patch(Polygon(outline,facecolor='none',edgecolor=color,lw=1.35))
                ax.scatter(*pts.T,s=9,c=color,linewidths=0)
                ax.text(*pts.mean(axis=0),f'N{i}',ha='center',va='center',fontsize=9,fontweight='bold',color='white',
                    bbox=dict(boxstyle='round,pad=.18',facecolor=color,edgecolor=color,lw=.5))
            ax.set_title(f"D = {D} · {c['N']}곳",fontsize=20,fontweight='bold',pad=27,color='#243449')
            ax.text(.5,1.012,f"코너 {c['corner']} · 변 {c['edge']} · 내부 {c['interior']}    |    직접 Escape {c['validated_branches']}/{c['N']}",
                transform=ax.transAxes,ha='center',fontsize=11,color='#40536a')
            ax.text(.5,-.015,'90도 회전대칭' if c['full_C4_symmetry'] else '코너 4곳 + 중앙 1곳 (전체 회전대칭은 아님)',
                transform=ax.transAxes,ha='center',fontsize=11,color='#40536a')
            ax.set(xlim=(-25,25),ylim=(-25,25),aspect='equal');ax.axis('off')
        fig.text(.5,.975,title,ha='center',va='top',fontsize=24,fontweight='bold',color='#243449')
        fig.text(.5,.913,subtitle,ha='center',fontsize=12.5,color='#56687e')
        handles=[Line2D([],[],color=green,lw=2,marker='o',label='초록: IC와 같은 자리의 직접 Escape 검증'),
                 Line2D([],[],color=orange,lw=2,marker='o',label='주황: IC 검증 · 직접 Escape 미완료')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.878),ncol=2,frameon=False,fontsize=12)
        fig.text(.5,.13,'각 배치: 병렬 IC 100만 회 · 모든 구현된 승자 분기 검사 · 선택 후 Escape 1만 회',ha='center',fontsize=11,color='#40536a')
        fig.text(.5,.095,'승자 한 곳만 최종 D로 직접 Escape합니다. 색 영역은 IC 데이터·보조 큐빗이며, 회색 선은 최종 데이터 경계입니다.',ha='center',fontsize=10.5,color='#40536a')
        fig.text(.5,.06,'IC 간 최소 Manhattan 거리 2 · 기존 하드웨어와 측정 구조 · Clifford/Y 대체 회로와 기존 단일 오류 기준',ha='center',fontsize=10.5,color='#40536a')
        fig.text(.5,.027,'빈 공간은 불가능 판정이 아닙니다. 실제 T 상태 충실도·완전한 회로 거리 D·전체 최대 용량은 인증하지 않았습니다.',ha='center',fontsize=10,color='#68798b')
        fig.subplots_adjust(left=.015,right=.985,top=.77,bottom=.19,wspace=.04)
        for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{filename}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    render(primary,'d5_verified_layouts','d = 5 · IC → 같은 자리의 직접 Escape',
           '세 최종 패치 위에 표시한 모든 초록 위치를 검증했습니다. 세 패치는 같은 좌표 축척입니다.')
    alternate=[byname['C4_inner_D19'],byname['sixteen_D23'] if primary[-1]['name']!='sixteen_D23' else byname['C4_mixed_D23']]
    render(alternate,'d5_alternatives','d = 5 · 별도로 시험한 대안 배치',
           'D=19의 내부 배치와 D=23의 다른 배치입니다. 대표 배치와 겹치는 대안이므로 위치 수를 합산하지 않습니다.')
    render([byname['C4_D15'],byname['center_D15']],'d5_D15_center',
           'd = 5, D = 15 · 중앙 한 곳 추가',
           '네 코너를 유지하며 중앙 IC의 안정자 연결을 구성하고, 5곳 모두 직접 Escape까지 검증했습니다.')
    with (OUT/'sites.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(site_rows[0]));w.writeheader();w.writerows(site_rows)
    evidence=OUT/'check_evidence';evidence.mkdir(exist_ok=True)
    for pattern in ('test_ic_d5*20261209.py','ic_d5_spaced_branches_20261209.py'):
        for p in sorted((ROOT/'tests').glob(pattern)):
            sources[str(p.relative_to(ROOT))]=main.study.sha(p);shutil.copyfile(p,evidence/p.name)
    summary=dict(primary_names=[c['name'] for c in primary],primary_counts={str(c['D']):c['N'] for c in primary},
        cases=cases,geometry=geometry,search_attempts=probes,source_sha256=sources,
        no_hardware_change=True,no_new_measurement_family=True,no_state_transport=True,no_small_L_escape=True,
        existing_d5_static_final_k=2,T_fidelity_or_full_circuit_distance_certified=False,unrestricted_maximum_claimed=False)
    main.study.atlas.write(OUT/'summary.json',summary)
    report=['D5 spaced in-place direct Escape: experiment report (2026-12-09)','',
        'Representative fully verified layouts: '+', '.join(f"D{c['D']}={c['N']}" for c in primary)+'.',
        'D15 keeps four original corners and adds one central triangular IC; its full footprint is not C4 symmetric.',
        'D19 and D23 representatives retain C4 symmetry. The D19 interior-only orbit is a separate verified alternative.',
        'Do not sum overlapping alternatives. Empty regions are not impossibility certificates.',
        'For these selected sites, full-IC atlas boundary-contact labels and initial injection-seed labels agree.','',
        'Rules and reasons:',
        '1. Preserve original four corners and the unchanged common per-D allocation. Original corner protrusions are permitted.',
        '   Every noncorner direct circuit uses only the standard full surface-code physical hardware, including ordinary ancillas.',
        '2. Separate complete IC data+ancilla supports (42 sites each), not just triangular data patches.',
        '   Minimum Manhattan distance 2 is a conservative selected clearance rule; it is not a universal physical necessity.',
        '   It prevents shared or nearest-neighbor occupied support across simultaneous ICs. Actual circuits still require audits.',
        '3. Use unreflected even-even canonical translations and exact rotations about D-1. This preserves the selected lattice phase.',
        '   Commutation, protected input syndrome and logical rank must still be solved at each location; parity alone is insufficient.',
        '4. Maximize a finite conflict-graph independent set of C4 candidate orbits with corners fixed.',
        '   Among ties prefer balanced edge/interior counts and low inverse-square proximity. These are design choices, not universal laws.',
        '5. Initial saved-witness C4 results are 4/8/12. The broader even-phase geometry-only C4 bounds are 4/8/16.',
        '   Geometry bounds are confined to that enumerated family and do not certify any Escape circuit.',
        '6. Build newly selected seams from the existing one/two-ancilla family; no additional post-data cat verification stage.',
        '   D15 near-center job118 is a new solved direct circuit. D23 job519 attempts are recorded independently.',
        '7. All ICs run in parallel. Choose uniformly among actual passes, reset losers with the existing ideal zero-duration convention,',
        '   and execute only the chosen in-place direct-to-D Escape. Escape footprints need not be mutually disjoint.','',
        'Validation: continuous physical IC prefix, signed X/Y/Z channel, no winner-data reset, no internal ideal MPP,',
        'nearest-neighbor CX and no simultaneous CX collisions, commuting grown k=1 / original d5 final static k=2,',
        'all single-fault misdecoded/undetected/opposite-observable collisions zero for every green canonical circuit.',
        'For every green rotated winner: ideal256, exact projected full-DEM agreement with its continuous single circuit,',
        'and no cross-IC fault terms. Each layout has 1M parallel IC trials and 10k adaptive trials at p=1e-4, gap>=20.',
        'Clifford/Y proxy only; actual T fidelity and full circuit-distance-D certification remain separate.',
        'The original final static k=2 is retained and must not be described as a d3-like static k=1 surface code.','',
        'Harness correction: permit winner=-1 exactly when all ICs reject. Preserve every actual winner branch, gate, noise and decoder.',
        'No-passing-IC trials execute no Escape and count as unaccepted attempts. Prior d3 evidence remains unchanged.','',
        'Layout | sites | verified | any IC pass / 1M | no IC pass / 10k | accepted / 10k | logical errors | unresolved winners']
    for c in cases:
        report.append(f"{c['name']} | {c['N']} | {c['validated_branches']} | {c['IC_any_pass']} | {c['adaptive_no_passing_IC']} | {c['accepted_trials']} | {c['accepted_errors']} | {c['unresolved_winner_trials']}")
    report += ['', 'Accepted counts of incomplete layouts cover only tested winners; they are not complete-layout yield estimates.',
               'Zero observed stochastic errors do not imply zero error probability. All work remains local; no commit or push.']
    (OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
    main.study.atlas.write(evidence/'manifest.json',dict(source_sha256=sources))
