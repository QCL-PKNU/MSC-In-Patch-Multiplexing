"""Reaggregate circuit evidence and raw branch trials without altering layouts."""
from collections import Counter
from pathlib import Path
import csv
import json

import numpy as np
import test_ic_edge_first_validation_20261207 as v


def failure_kind(job):
    if job['passed']:return 'validated'
    error = job.get('error','')
    if 'outside allocation' in error or 'outside canonical allocation' in error:
        return 'fixed_construction_outside_hardware'
    if 'anticommutes' in error:
        return 'fixed_stabilizer_incompatible_with_output_logical'
    if job['status']=='single_fault_audit_failed':return 'single_fault_audit_failed'
    solver = v.last_solver(job.get('construction',{}))
    if solver.get('solver_status')==2:return 'current_constraint_family_infeasible'
    if solver.get('solver_status')==1:return 'search_time_limit_unresolved'
    return job['status']


def check_source(source):
    assert v.study.sha(v.ROOT/source['source_manifest'])==source['source_manifest_sha256']
    assert v.study.sha(v.ROOT/source['test_source_snapshot'])==source['test_source_sha256']
    for p,h in v.read(v.ROOT/source['source_manifest']).items():
        if p.startswith('code/src/'):
            assert v.study.sha(v.ROOT/p)==h
    if 'branch_source_snapshot' in source:
        assert v.study.sha(v.ROOT/source['branch_source_snapshot'])==source['branch_source_sha256']


def test_final_report():
    assert v.read(v.OUT/'escape_candidates_complete.json')['completed']
    rows = [];site_rows = [];records = []
    for d,D in v.CASES:
        lp = v.LAYOUTS/f'd{d}_D{D}.json';r = v.read(lp)
        folder = v.OUT/f'd{d}_D{D}'
        ic = v.read(folder/'ic_million.json');br = v.read(folder/'branch_validation.json')
        assert ic['completed'] and br['completed']
        assert ic['layout_sha256']==br['layout_sha256']==v.study.sha(lp)
        assert ic['shots']==1_000_000
        assert sum(ic['passed_count_histogram'])==ic['shots']
        assert sum(i*n for i,n in enumerate(ic['passed_count_histogram']))==ic['individual_passes']
        assert sum(ic['per_site_passes'])==ic['individual_passes']
        check_source(ic['source']);check_source(br['source'])
        raw = folder/'branch_trials.npz'
        assert v.study.sha(raw)==br['trials_sha256']
        with np.load(raw) as arrays:
            winners = arrays['winners'];tested = arrays['tested'];passes = arrays['passes']
            assert len(winners)==br['adaptive_trials']==10000
            good = {x['site'] for x in br['sites'] if x['passed']}
            assert np.array_equal(tested,np.isin(winners,sorted(good)))
            assert np.all(passes[winners[winners>=0],np.flatnonzero(winners>=0)])
            assert int(tested.sum())==br['trials_with_tested_Escape']
            accepted_errors = int(arrays['errors'].sum())
            assert not np.any(arrays['errors']&~arrays['kept'])
            for x in br['sites']:
                mask = winners==x['site']
                assert x['selected_trials']==int(mask.sum())
                assert x['escape_tested_trials']==int(tested[mask].sum())
                assert x['accepted_trials']==int(arrays['kept'][mask].sum())
                assert x['accepted_errors']==int(arrays['errors'][mask].sum())
        valid = Counter();failures = Counter();all_kinds = Counter();n = 0
        for s,x in zip(r['layout']['selected'],br['sites']):
            assert s['index']==x['index']
            frame = v.SiteFrame(complex(*s['origin_xy']),1j**s['turn'],s['reflected'])
            kind = v.study.atlas.location({frame(q) for q in v.study.atlas.cmp.footprint(3)},D)
            all_kinds[kind]+=1
            jp = folder/'jobs'/f"{s['job']:04d}.json";job = v.read(jp)
            assert v.study.sha(jp)==br['job_evidence_sha256'][str(jp.relative_to(v.ROOT))]
            assert v.study.sha(v.ROOT/job['old_evidence'])==job['old_evidence_sha256']
            check_source(job['source'])
            reason = failure_kind(job)
            if x['passed']:
                valid[kind]+=1;n+=1
                assert job['passed'] and job['audit']['complete_channel']['quantum_channel_preserved']
                assert x['projected_full_DEM_equals_single'] and x['no_cross_IC_fault_terms']
            else:failures[reason]+=1
            site_rows.append(dict(d=d,D=D,site=x['site'],index=s['index'],job=s['job'],location=kind,
                origin_xy=s['origin_xy'],turn=s['turn'],reflected=s['reflected'],IC_validated=True,
                Escape_validated=x['passed'],reason=reason,error=job.get('error'),
                selected_trials=x['selected_trials'],tested_trials=x['escape_tested_trials'],
                accepted=x['accepted_trials'],accepted_errors=x['accepted_errors']))
        assert n==br['validated_branches']
        assert all(all_kinds[k]==r['layout'][k] for k in ('corner','edge','interior'))
        row = dict(d=d,D=D,N=r['layout']['N'],corner=r['layout']['corner'],edge=r['layout']['edge'],
                   interior=r['layout']['interior'],IC_validated=ic['parallel_ICs'],IC_trials=ic['shots'],
                   single_IC_acceptance=ic['individual_acceptance'],any_IC_passed=ic['at_least_one_passed'],
                   Escape_corner=valid['corner'],Escape_edge=valid['edge'],Escape_interior=valid['interior'],
                   Escape_validated=n,Escape_unresolved=r['layout']['N']-n,
                   adaptive_branch_trials=br['adaptive_trials'],tested_Escape_trials=br['trials_with_tested_Escape'],
                   unresolved_winner_trials=br['trials_with_unresolved_winner'],accepted_errors=accepted_errors,
                   overall_final_acceptance=None,failure_reasons=dict(failures))
        rows.append(row);records.append((r,br))
    for name,data in [('summary',rows),('sites',site_rows)]:
        with (v.OUT/f'{name}.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    v.write(v.OUT/'summary.json',dict(rows=rows,completed=True,all_parallel_ICs_validated=True,
        all_Escape_sites_validated=all(x['Escape_unresolved']==0 for x in rows),
        total_parallel_IC_trials=sum(x['IC_trials'] for x in rows),
        total_adaptive_branch_trials=sum(x['adaptive_branch_trials'] for x in rows),
        meaning='All slots passed actual parallel IC checks; only listed Escape branches passed the current construction and full-array audit.',
        limitation='Failure to construct does not prove physical impossibility. No overall final acceptance can be inferred for unresolved layouts.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(15,11))
    for ax,(r,br),row in zip(axes.flat,records,rows):
        L = r['D']-1;a = np.array(r['allocation_xy'])-np.array([L,0])
        ax.scatter(a[:,0],a[:,1],s=3,color='#e1e5e8')
        ax.plot([-L,0,L,0,-L],[0,-L,0,L,0],'--',lw=.7,color='#909ba5')
        for s,x in zip(r['layout']['selected'],br['sites']):
            a = np.array(s['support_xy'])-np.array([L,0]);color = '#20834f' if x['passed'] else '#dc8b28'
            ax.scatter(a[:,0],a[:,1],s=12,facecolors=color if x['passed'] else 'white',edgecolors=color,linewidths=.65)
        ax.set_title(f"d={r['d']}, D={r['D']} | IC: {row['IC_validated']}/{row['N']} passed\n"
                     f"Escape: {row['Escape_validated']}/{row['N']} validated",fontsize=12)
        ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-25,25);ax.set_ylim(-25,25)
    fig.suptitle('Actual circuit validation of the unchanged regular layouts',fontsize=17,y=.97)
    fig.text(.5,.04,'All colored ICs passed parallel operation checks. Green: Escape also validated.\n'
             'Orange: Escape unresolved with current constructors; not a proof of impossibility.\n'
             'Each layout: 1,000,000 IC trials + 10,000 adaptive branch-validation trials (unresolved winners recorded separately).',
             ha='center',fontsize=10,linespacing=1.5)
    fig.subplots_adjust(top=.88,bottom=.12,hspace=.23,wspace=.12)
    for ext in ('png','pdf'):fig.savefig(v.OUT/f'validation_map.{ext}',dpi=180)
    plt.close(fig)
    lines = ['규칙 배치 실제 회로 검증 (2026-12-07)',
             '새 배치의 위치, 방향, 하드웨어를 바꾸지 않았다.',
             'IC: 데이터·보조 큐비트 전체 비중첩, chunk flow, 단독 대비 noisy wire trace, projected detector DEM, CX locality/collision 검증.',
             '각 배치 100만 회, p=1e-4. IC 통과율은 최종 Escape 수락률이 아니다.',
             'Escape: 후보 72개 대표 좌표를 재검사; 통과 회로는 실제 138개 배치 위치로 변환하여 검증.',
             '전체 IC를 동시에 실행한 뒤 승자 외 모든 IC를 Reset. 검증된 각 승자 경로의 전체 오류모델은 단독 E2E와 일치.',
             '각 배치 추가 1만 회에서 실제 통과 IC 중 균일 선택. Escape 미구현 승자는 재선택하거나 실패로 집계하지 않고 미해결로 기록.',
             '논리 관측량 주석의 기존 IC/각 graft 간 기록 기준 차이는 측정 기록의 XOR로 정렬. 물리 게이트·측정·상태 재준비는 추가하지 않음.',
             '시뮬레이션: 기존 Clifford/Y proxy, 독립 depolarizing 잡음, ideal zero-duration loser Reset.',
             '검증 실패/미해결은 현재 구성법의 한계이며 다른 Escape 설계의 불가능성 증명이 아니다.',
             '',json.dumps(rows,ensure_ascii=False,indent=2)]
    (v.OUT/'report.txt').write_text('\n'.join(lines)+'\n')
