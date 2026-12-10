"""Verify immutable evidence and draw the formerly orange orbit in context."""
from itertools import combinations
from pathlib import Path
import csv
import shutil
import numpy as np
import stim
import ic_d5_d23_completion_20261209 as c
from test_ic_escape_validation_map_20261208 import hull
from cultiv._construction._surface_code import make_surface_code


def test_completed_report():
    sources={}
    def read(p):
        sources[str(p.relative_to(c.ROOT))]=c.study.sha(p)
        return c.main.read(p)
    def case(folder,D,name):
        lp=folder/f'layouts/d5_D{D}.json';layout=read(lp)
        vp=folder/f'validation/d5_D{D}';ic=read(vp/'ic_million.json');branch=read(vp/'branch_validation.json')
        assert ic['completed'] and branch['completed'] and ic['shots']==1000000 and branch['adaptive_trials']==10000
        assert c.study.sha(lp)==ic['layout_sha256']==branch['layout_sha256']
        selected=layout['layout']['selected'];green=[]
        for i,(s,b) in enumerate(zip(selected,branch['sites'])):
            assert b['site']==i and b['index']==s['index'];green.append(b['passed'])
            jp=vp/'jobs'/f"{s['job']:04d}.json";row=read(jp)
            assert c.study.sha(jp)==branch['job_evidence_sha256'][str(jp.relative_to(c.ROOT))]
            if not b['passed']:continue
            assert row['passed'] and row['audit']['complete_channel']['quantum_channel_preserved']
            assert all(row['audit']['single_faults'][k]==0 for k in ('misdecoded','undetected','opposite_observable_collisions'))
            assert all(b[k] for k in ('projected_full_DEM_equals_single','winner_IC_data_never_reset',
                'no_cross_IC_fault_terms','full_prefix_matches_frozen_IC_run','ideal_256_shots'))
            cp=jp.with_suffix('.stim');sources[str(cp.relative_to(c.ROOT))]=c.study.sha(cp)
            assert c.study.sha(cp)==b['canonical_circuit_evidence_sha256']
            circuit=stim.Circuit(cp.read_text());assert c.study.atlas.cmp.digest(circuit)==row['circuit_sha256']
            used={complex(*q[:2]) for q in circuit.get_final_qubit_coordinates().values()}
            placed={(D-1)+1j**s['turn']*(q-(D-1)) for q in used};assert not s['reflected']
            assert placed<=c.study.allocation(D)
            if s['job']!=1:assert placed<=make_surface_code(D,D).used_set
        assert len(selected)==len(branch['sites'])
        assert sum(green)==branch['validated_branches']
        gap=min(c.main.previous.distance(a,b) for a,b in combinations(selected,2));assert gap>=2
        assert all(ic[k] for k in ('noisy_per_wire_trace_equal','projected_detector_DEM_equal','no_cross_IC_noise_mechanisms',
            'nearest_neighbor_CX','no_simultaneous_CX_collisions'))
        trial=vp/'branch_trials.npz';sources[str(trial.relative_to(c.ROOT))]=c.study.sha(trial)
        assert c.study.sha(trial)==branch['trials_sha256']
        return dict(D=D,name=name,N=len(selected),sites=selected,green=green,allocation=layout['allocation_xy'],
            corner=layout['layout']['corner'],edge=layout['layout']['edge'],interior=layout['layout']['interior'],
            verified=sum(green),minimum_support_distance=gap,IC_trials=ic['shots'],adaptive_trials=branch['adaptive_trials'],
            accepted=sum(s.get('accepted_trials',0) for s in branch['sites']),
            errors=sum(s.get('accepted_errors',0) for s in branch['sites']),unresolved_trials=branch['trials_with_unresolved_winner'])
    before=case(c.main.OUT/'sixteen',23,'before');after=case(c.OUT,23,'after')
    assert before['sites']==after['sites'] and before['verified']==12 and after['verified']==16
    assert after['unresolved_trials']==0
    assert before['green']==[True]*12+[False]*4 and all(after['green'])
    primary=[case(c.main.OUT/'center',15,'D15'),case(c.main.OUT,19,'D19'),after]
    inputs=read(c.OUT/'validation_inputs.json');c.main.check_hashes(inputs['source_sha256'])
    witness=read(c.ROOT/inputs['selected_witness'])
    assert witness['construction']['schedule']==[5,2]
    assert witness['construction']['grown']['encoded_qubits']==1 and witness['construction']['final']['encoded_qubits']==2
    assert witness['construction']['grown']['anticommuting_pairs']==witness['construction']['final']['anticommuting_pairs']==0
    control=witness['construction']['first_search'];assert control['reference_preparation']
    stage=read(c.ROOT/control['stage_source'])
    assert stage['recipe']['selected']==witness['construction']['first_recipe']['selected']
    original_init={tuple(t['xy']):t['basis'] for t in stage['recipe']['initialization']}
    final_init={tuple(t['xy']):t['basis'] for t in witness['construction']['first_recipe']['initialization']}
    assert original_init.keys()==final_init.keys()
    changed=sum(original_init[q]!=final_init[q] for q in original_init)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Polygon
    from matplotlib.lines import Line2D
    font=Path('/tmp/NanumGothic-Regular.ttf');font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False})
    green='#087f5b';orange='#e98b19'
    def render(panels,filename,title,titles,subtitle):
        fig,axes=plt.subplots(1,len(panels),figsize=(7.2*len(panels),9),squeeze=False)
        for ax,r,label in zip(axes.flat,panels,titles):
            D=r['D'];L=D-1
            ax.add_patch(Polygon([[-L,0],[0,-L],[L,0],[0,L]],facecolor='#f8fafc',edgecolor='#65758a',lw=1.3))
            for t in make_surface_code(D,D).tiles:
                pts=np.array([[q.real-L,q.imag] for q in t.data_set])
                if len(pts)>=3:ax.add_patch(Polygon(hull(pts),facecolor='#6c94ba' if t.basis=='X' else '#e7a5a5',edgecolor='none',alpha=.09))
            points=np.array(r['allocation'])-[L,0];ax.scatter(*points.T,s=4,c='#cdd5df',linewidths=0)
            for i,(s,passed) in enumerate(zip(r['sites'],r['green'])):
                pts=np.array(s['support_xy'])-[L,0];color=green if passed else orange
                outline=hull([(x+dx,y+dy) for x,y in pts for dx,dy in ((-.22,-.22),(-.22,.22),(.22,-.22),(.22,.22))])
                ax.add_patch(Polygon(outline,facecolor=color,edgecolor='none',alpha=.18))
                ax.add_patch(Polygon(outline,facecolor='none',edgecolor=color,lw=2.1 if D==23 and i>=12 else 1.2))
                ax.scatter(*pts.T,s=9,c=color,linewidths=0)
                ax.text(*pts.mean(axis=0),f'N{i}',ha='center',va='center',fontsize=9,fontweight='bold',color='white',
                    bbox=dict(boxstyle='round,pad=.18',facecolor=color,edgecolor=color,lw=.5))
            ax.set_title(label,fontsize=20,fontweight='bold',pad=28,color='#243449')
            ax.text(.5,1.012,f"코너 {r['corner']} · 변 {r['edge']} · 내부 {r['interior']}  |  직접 Escape {r['verified']}/{r['N']}",
                transform=ax.transAxes,ha='center',fontsize=11,color='#40536a')
            ax.set(xlim=(-25,25),ylim=(-25,25),aspect='equal');ax.axis('off')
        fig.text(.5,.975,title,ha='center',va='top',fontsize=23,fontweight='bold',color='#243449')
        fig.text(.5,.912,subtitle,ha='center',fontsize=12,color='#56687e')
        fig.legend(handles=[Line2D([],[],color=green,lw=2,marker='o',label='초록: IC와 같은 자리의 직접 Escape 검증'),
            Line2D([],[],color=orange,lw=2,marker='o',label='주황: IC 검증 · 직접 Escape 미완료')],
            loc='upper center',bbox_to_anchor=(.5,.875),ncol=2,frameon=False,fontsize=11)
        fig.text(.5,.13,'D=23의 16개 IC 위치와 하드웨어 유지 · 기존 [5,2] 측정 단계 · 추가 측정·상태 이동 없음',ha='center',fontsize=11,color='#40536a')
        fig.text(.5,.095,'IC 100만 회의 기존 증거와 16개 전체 승자 분기 검증 · 새 선택 후 Escape 1만 회',ha='center',fontsize=10.5,color='#40536a')
        fig.text(.5,.06,'색 영역은 IC 데이터·보조 큐빗. 승자로 선택된 한 곳만 최종 D로 직접 Escape합니다.',ha='center',fontsize=10.5,color='#40536a')
        fig.text(.5,.027,'Clifford/Y 대체 회로와 기존 d5 기준(최종 정적 k=2). 실제 T 충실도·전체 회로 거리 인증은 별도입니다.',ha='center',fontsize=10,color='#68798b')
        fig.subplots_adjust(left=.015,right=.985,top=.77,bottom=.18,wspace=.04)
        for ext in ('png','pdf','svg'):fig.savefig(c.OUT/f'{filename}.{ext}',dpi=220,facecolor='white')
        plt.close(fig)
    render([before,after],'d5_D23_before_after','d = 5, D = 23 · 주황색 네 곳의 직접 Escape 검증',
        ['이전 · 12/16 검증','완료 · 16/16 검증'],'N12–N15의 위치를 그대로 유지하고, 기존 측정 구조 안에서 직접 Escape 회로를 찾았습니다.')
    render(primary,'d5_completed_layouts','d = 5 · IC와 직접 Escape 검증 완료 배치',
        ['D = 15 · 5곳','D = 19 · 8곳','D = 23 · 16곳'],'D=15는 네 코너와 중앙 한 곳, D=19·23은 90도 회전대칭 배치입니다.')
    attempts=[]
    for p in sorted((c.OUT/'attempts').glob('*.json')):
        r=read(p);assert r['completed']
        attempts.append(dict(tag=r['tag'],status=r['status'],passed=r['passed'],seconds=r['seconds'],
            faults=r.get('audit',{}).get('single_faults'),error=r.get('error')))
    evidence=c.OUT/'check_evidence';evidence.mkdir(exist_ok=True)
    for pattern in ('*ic_d5_d23_completion*20261209.py','ic_d5_d23_*sat_20261209.py'):
        for p in sorted((c.ROOT/'tests').glob(pattern)):
            sources[str(p.relative_to(c.ROOT))]=c.study.sha(p);shutil.copyfile(p,evidence/p.name)
    c.study.atlas.write(c.OUT/'summary.json',dict(completed=True,all_16_direct_Escape_verified=True,
        previous=before,current=after,primary=primary,selected_witness=inputs['selected_witness'],
        preparation_changes_relative_to_failed_free_solution=changed,same_seam_checks_as_failed_free_solution=True,
        final_reference_initialization=True,IC_million_reused_unchanged=True,search_attempts=attempts,
        source_sha256=sources,new_hardware=False,new_measurement_family=False,state_transport=False,
        existing_d5_final_static_k=2,T_fidelity_or_full_circuit_distance_certified=False))
    report=['D5 D23: completion of the four previously orange positions','',
        'All 16 sites of the previously proposed 16-site layout now pass in-place direct Escape.',
        'The four added acceptance results are canonical job519, origin [24,-2], turns 0/1/2/3, labels N12-N15.',
        'No IC positions or hardware were changed. Corners4 + edges4 + interiors8; C4 symmetry and support gap>=2 remain.','',
        'Search: extend exact-constraint solver budgets; try independent subpools and equivalent cardinality-network encodings.',
        'Searching all already-allowed product initializations immediately produced commuting grown k1 / final k2 seams.',
        'Those free-initialization physical circuits failed the unchanged single-fault audit (25 misdecoded, 1 undetected, 13 collisions).',
        'For the same seam, the original reference product preparation also preserves all input syndromes and logical channels.',
        f'Restore that reference preparation ({changed} new-data basis choices differ from the failed free solution).',
        'No additional measurement stage is needed. The existing [5,2] schedule and one/two-ancilla measurement family remain.',
        'The accepted circuit passes the actual signed X/Y/Z channel and all three exhaustive single-fault failure metrics are zero.',
        'Finding a static seam alone was not treated as physical acceptance. All intermediate failures remain recorded.','',
        f'Selected witness: {inputs["selected_witness"]}',f'Single faults: {witness["audit"]["single_faults"]}',
        f'Parallel all-winner branches: {after["verified"]}/16; unresolved winner trials: {after["unresolved_trials"]}.',
        f'Fresh adaptive trials: {after["adaptive_trials"]}; accepted: {after["accepted"]}; accepted logical errors: {after["errors"]}.',
        'The unchanged 1,000,000-shot parallel IC evidence is reused byte-for-byte, not counted as another independent sample.',
        'Every branch: exact projected full DEM vs continuous single circuit, original IC prefix, no winner-data reset,',
        'no cross-IC noise terms, ideal256, and all noncorner physical sites confined to standard surface hardware.',
        'p=1e-4, gap>=20, uniform actual passing-winner selection, existing ideal zero-duration loser resets.',
        'Scope: Clifford/Y proxy and original d5 final static k2; not actual T fidelity or full circuit-distance certification.',
        'Earlier 12-site and 16-site incomplete evidence remains untouched. Updated d5 representative counts: 5/8/16.',
        'All changes are local; no commit or push.']
    (c.OUT/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
