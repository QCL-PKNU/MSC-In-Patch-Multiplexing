"""Independent aggregation of fixed-layout circuit and raw branch evidence."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
import pytest
import test_ic_edge_first_validation_20261207 as v

ROOT=v.ROOT
OLD=ROOT/'code/docs/ic_edge_first_validation_20261207'
OUT=ROOT/'code/docs/ic_regular_escape_combined_20261207'
PROPOSAL=ROOT/'code/docs/ic_regular_escape_d5_proposal_20261207'


def aggregate(d,D,folder):
    lp=v.LAYOUTS/f'd{d}_D{D}.json';layout=v.read(lp)
    br=v.read(folder/'branch_validation.json');ic=v.read(OLD/f'd{d}_D{D}'/'ic_million.json')
    assert br['completed'] and br['layout_sha256']==ic['layout_sha256']==v.study.sha(lp)
    assert v.study.sha(folder/'branch_trials.npz')==br['trials_sha256']
    with np.load(folder/'branch_trials.npz') as a:
        winners=a['winners'];tested=a['tested'];passes=a['passes'];kept=a['kept'];errors=a['errors']
        assert len(winners)==br['adaptive_trials']==10000
        valid={s['site'] for s in br['sites'] if s['passed']}
        assert np.array_equal(tested,np.isin(winners,sorted(valid)))
        assert np.all(passes[winners[winners>=0],np.flatnonzero(winners>=0)])
        assert not np.any(errors&~kept)
        counts=(int(tested.sum()),int(kept.sum()),int(errors.sum()))
    by_kind=Counter();protocols=Counter();sites=[];widths=[]
    for s,x in zip(layout['layout']['selected'],br['sites']):
        assert s['index']==x['index']
        frame=v.SiteFrame(complex(*s['origin_xy']),1j**s['turn'],s['reflected'])
        kind=v.study.atlas.location({frame(q) for q in v.study.atlas.cmp.footprint(3)},D)
        jp=folder/'jobs'/f"{s['job']:04d}.json";job=v.read(jp)
        assert v.study.sha(jp)==br['job_evidence_sha256'][str(jp.relative_to(ROOT))]
        protocol=job.get('selected_protocol','previous_direct_graft')
        if x['passed']:
            assert job['passed'] and job['audit']['passed']
            assert job['audit']['complete_channel']['quantum_channel_preserved']
            assert x['projected_full_DEM_equals_single'] and x['no_cross_IC_fault_terms']
            by_kind[kind]+=1;protocols[protocol]+=1
            if protocol!='previous_direct_graft':
                if protocol=='pre_graft_encoded_state_transport':
                    assert x['deformation_lifecycle']['original_Gidney_escape_suffix_exact']
                    assert x['deformation_lifecycle']['physical_transport_reconstruction_exact']
                    assert x['deformation_lifecycle']['physical_transport_before_graft']
                else:
                    assert x['deformation_lifecycle']['original_IC_and_Gidney_prefix_exact']
                assert x['deformation_lifecycle']['full_signed_XYZ_channel_verified']
                widths.append(job['geometry']['core_width'])
        sites.append(dict(d=d,D=D,site=x['site'],index=s['index'],location=kind,
            job=s['job'],origin=s['origin_xy'],turn=s['turn'],reflected=s['reflected'],
            IC_passed=True,Escape_passed=x['passed'],protocol=protocol,
            selected_trials=x['selected_trials'],tested_trials=x['escape_tested_trials'],
            accepted_trials=x['accepted_trials'],accepted_errors=x['accepted_errors']))
    n=sum(by_kind.values());assert n==br['validated_branches']
    row=dict(d=d,D=D,N=len(sites),corner=layout['layout']['corner'],edge=layout['layout']['edge'],
        interior=layout['layout']['interior'],Escape_corner=by_kind['corner'],Escape_edge=by_kind['edge'],
        Escape_interior=by_kind['interior'],Escape_validated=n,Escape_unresolved=len(sites)-n,
        existing_direct_branches=protocols['previous_direct_graft'],new_deformation_branches=n-protocols['previous_direct_graft'],
        IC_trials=ic['shots'],branch_trials=len(winners),tested_Escape_trials=counts[0],accepted_trials=counts[1],
        accepted_errors=counts[2],overall_final_acceptance=counts[1]/len(winners) if n==len(sites) else None,
        intermediate_core_width_min=min(widths) if widths else None,
        intermediate_core_width_max=max(widths) if widths else None,protocols=dict(protocols))
    return row,sites,layout,br


def test_result_report():
    rows=[];sites=[];figures=[]
    for d,D in v.CASES:
        source=(OUT if d==3 else OLD)/f'd{d}_D{D}'
        row,ss,layout,br=aggregate(d,D,source)
        rows.append(row);sites.extend(ss);figures.append((layout,ss,row))
    proposals=[]
    for D in (19,23):
        row,ss,_,_=aggregate(5,D,PROPOSAL/f'd5_D{D}')
        row.update(adopted=False,new_branches_end_at_k1=True,original_approved_endpoint_k=2)
        proposals.append(row)
    assert sum(r['N'] for r in rows)==138
    assert all(r['IC_trials']==1_000_000 for r in rows)
    assert [r['Escape_validated'] for r in rows]==[21,17,49,4,8,5]
    for name,data in [('summary',rows),('sites',sites),('d5_proposal',proposals)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    v.write(OUT/'summary.json',dict(rows=rows,d5_proposals=proposals,
        total_slots=138,Escape_validated=sum(r['Escape_validated'] for r in rows),
        existing_direct_graft_slots=43,new_deformation_slots=sum(r['new_deformation_branches'] for r in rows),
        all_layouts_fully_resolved=False,new_protocols_adopted_into_old_results=False,
        final_rates_not_reused_from_previous_layouts=True,
        source_runner_sha256=v.study.sha(Path(__file__))))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,11))
    for ax,(layout,ss,row) in zip(axes.flat,figures):
        L=row['D']-1;allocation=np.array(layout['allocation_xy'])-np.array([L,0])
        ax.scatter(allocation[:,0],allocation[:,1],s=3,color='#e1e5e8')
        ax.plot([-L,0,L,0,-L],[0,-L,0,L,0],'--',lw=.7,color='#909ba5')
        for s,x in zip(layout['layout']['selected'],ss):
            xy=np.array(s['support_xy'])-np.array([L,0])
            color=('#26794f' if x['protocol']=='previous_direct_graft' else '#2d72b9') if x['Escape_passed'] else '#dc8b28'
            ax.scatter(xy[:,0],xy[:,1],s=12,facecolors=color if x['Escape_passed'] else 'white',edgecolors=color,linewidths=.65)
        ax.set_title(f"d={row['d']}, D={row['D']} | Escape {row['Escape_validated']}/{row['N']}\n"
                     f"Corner / Edge / Interior: {row['Escape_corner']} / {row['Escape_edge']} / {row['Escape_interior']}",fontsize=12)
        ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-25,25);ax.set_ylim(-25,25)
    fig.suptitle('Fixed IC layouts: validated Escape circuits and remaining gaps',fontsize=17,y=.97)
    fig.text(.5,.04,'All 138 IC slots passed parallel-operation checks.\n'
        'Green: previous direct graft. Blue: Gidney graft + verified surface-code deformation/transfer.\n'
        'Orange: no accepted Escape constructed. d5 k=1 alternatives are excluded from this figure.',ha='center',fontsize=10,linespacing=1.5)
    fig.subplots_adjust(top=.88,bottom=.12,hspace=.23,wspace=.12)
    for ext in ('png','pdf'):fig.savefig(OUT/f'validation_map.{ext}',dpi=180)
    plt.close(fig)
    lines=[
        '새 규칙 배치 Escape 구현·검증 결과 (2026-12-07)',
        '요청 전체가 해결된 것은 아니다. 고정된 138개 IC 중 104개 자리에서 실제 연속 Escape 경로를 검증했다.',
        '기존 직접 graft 43자리와 새 Gidney Escape 이후 경계 변형/격자 정렬 61자리를 구분한다.',
        '새 회로는 선택된 IC 위치·방향·공통 하드웨어를 유지한다. 첫 Gidney graft/ablation의 실제 게이트·TICK 접두열은 원본과 일치한다.',
        '새 단계: 중간 matchable 코드에서 surface-code core를 남긴다. 필요한 경우 RZ-CX-MX로 core 데이터를 이웃 격자로 옮기며 측정 기록으로 Pauli frame을 추적한다. 이후 원래 D 패치로 경계를 성장시킨다.',
        '이 격자 정렬은 Gidney Escape를 마친 뒤 수행한다. IC 직후 상태를 새로 준비하거나, 성공 승자를 다시 선택하지 않는다.',
        '원래 IC 물리 자리는 논리 상태가 중간 surface-code에 보존된 뒤 측정/Reset되어 다시 사용될 수 있다. 이는 직접 graft의 영구 seed-data 유지 조건과 다른 새 프로토콜이다.',
        '검증: 전체 signed X/Y/Z 채널, 모든 물리 chunk, 최근접 게이트·동시 충돌·하드웨어 포함, 무잡음 256회, 모든 단일 오류 DEM 항의 undetected/misdecoded/opposite-observable 검사.',
        '전체 병렬 IC와 연결: 패자 전체 Reset, 승자의 실제 상태·측정 기록 유지, 단독 연결 회로와 전체 분기의 projected DEM 확률 일치(1e-12), cross-IC fault 부재, 각 배치 실제 승자 선택 1만 회.',
        'd3 새 분기 실험 3만 회. d5의 기존 k=2 분기는 앞서 검증한 원자료를 재사용했고, k=1 대안은 별도 2만 회로 검증했다.',
        '초기 병렬 IC 100만 회/배치는 기존 동일 회로의 검증 증거를 재사용한다. 새 프로토콜의 최종 수락률을 100만 회 측정한 것으로 해석하면 안 된다.',
        '새 경계 변형은 추가 라운드와 중간 코드 축소를 포함한다. 모든 시간 구간에서 코드 거리가 최종 D인 것은 아니며, 원본 Gidney와 같은 비용·논리 오류율을 주장하지 않는다.',
        'd3 D19의 미해결 16개 변 자리: 현재 고정된 IC 방향의 원본 사각 graft를 놓을 안쪽 폭이 3으로, 이 구현의 필요한 폭 6보다 작다. 새 직접 graft 후보에서도 검증된 해를 얻지 못했다. 물리적 불가능성 증명은 아니다.',
        'd5 k=1 대안은 승인된 원본 k=2 구조와 달라 기존 결과에 적용하지 않았다. 비교 조건 변경의 검토가 필요하다.',
        '시뮬레이션 범위: Clifford/Y proxy, p=1e-4 독립 depolarizing 잡음, gap>=20, 이상적·추가 시간 없는 패자 Reset.',
        '원리 출처: Gidney, Shutty, Jones, Magic state cultivation, §2.4 https://arxiv.org/html/2409.17595v1#S2.SS4 . 추가 경계 변형/격자 정렬은 이 프로젝트의 확장이다.',
        '',json.dumps(rows,ensure_ascii=False,indent=2),'', '별도 d5 구조 변경 후보:',json.dumps(proposals,ensure_ascii=False,indent=2)]
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
