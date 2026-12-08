"""Reconcile d3 and d5 evidence and draw one six-panel verified layout figure."""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import shutil

import test_ic_d5_transport_complete_20261207 as d5
import test_ic_d3_d19_inward_20261207 as d3
import test_ic_regular_escape_results_20261207 as results
import test_ic_verified_layout_plot_20261207 as plot

ROOT=d5.ROOT
OUT=ROOT/'code/docs/ic_d3_d5_final_20261207'


def wilson(k,n):
    z=1.959963984540054;a=k/n
    m=(a+z*z/(2*n))/(1+z*z/n)
    r=z*math.sqrt(a*(1-a)/n+z*z/(4*n*n))/(1+z*z/n)
    return [m-r,m+r]


def test_summary_and_combined_figure(monkeypatch):
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];sites=[];cases=[];sources={};details=[]
    for d,D in d5.v.CASES:
        with monkeypatch.context() as m:
            if d==5:
                m.setattr(d5.v,'LAYOUTS',d5.LAYOUTS)
                m.setattr(results,'OLD',d5.OUT)
                folder=d5.OUT/f'd5_D{D}'
            elif D==19:
                m.setattr(d5.v,'LAYOUTS',d3.LAYOUTS)
                m.setattr(results,'OLD',d3.OUT)
                folder=d3.OUT/'d3_D19'
            else:
                folder=d3.PRIOR/f'd3_D{D}'
            row,ss,layout,branch=results.aggregate(d,D,folder)
            lp=d5.v.LAYOUTS/f'd{d}_D{D}.json'
            for p in (lp,folder/'branch_validation.json',folder/'branch_trials.npz'):
                sources[str(p.relative_to(ROOT))]=d5.g.sha(p)
        assert branch['all_sites_escape_validated'] and row['Escape_unresolved']==0
        rows.append(row);sites.extend(ss)
        counts=Counter(x['location'] for x in ss)
        selected=[dict(s,location=x['location']) for s,x in zip(layout['layout']['selected'],ss)]
        used=set()
        for s in selected:
            qs=d5.g.support(s);assert not qs & used;used.update(qs)
        assert used<={complex(*q) for q in layout['allocation_xy']}
        cases.append(dict(d=d,D=D,counts={k:counts[k] for k in plot.KINDS},
                          sites=selected,allocation_xy=layout['allocation_xy']))
        icpath=(d5.OUT/f'd5_D{D}/ic_million.json' if d==5 else
                d3.OUT/'d3_D19/ic_million.json' if D==19 else
                d3.OLD/f'd3_D{D}/ic_million.json')
        ic=d5.g.read(icpath);sources[str(icpath.relative_to(ROOT))]=d5.g.sha(icpath)
        assert ic['shots']==1_000_000
        routing=[]
        for site in ss:
            if site['protocol']=='pre_graft_encoded_state_transport':
                job=d5.g.read(folder/'jobs'/f"{site['job']:04d}.json")
                routing.append(job['geometry']['routing'])
        details.append(dict(d=d,D=D,IC_shots=ic['shots'],IC_individual_acceptance=ic['individual_acceptance'],
            shots_with_any_IC_pass=ic['at_least_one_passed'],Escape_shots=row['branch_trials'],
            final_accepted=row['accepted_trials'],final_acceptance=row['overall_final_acceptance'],
            final_acceptance_wilson95=wilson(row['accepted_trials'],row['branch_trials']),
            accepted_logical_errors=row['accepted_errors'],
            accepted_logical_error_wilson95=wilson(row['accepted_errors'],row['accepted_trials']),
            hardware_qubits=ic['allocation_qubits'],IC_active_qubits=ic['active_qubits'],
            pre_graft_state_transfer_sites=len(routing),
            transfer_hops_range=[min(r['hops'] for r in routing),max(r['hops'] for r in routing)] if routing else None,
            transfer_parallel_layers_range=[min(r['parallel_layers'] for r in routing),max(r['parallel_layers'] for r in routing)] if routing else None,
            rerun_this_turn=d==5))
    assert [(r['Escape_corner'],r['Escape_edge'],r['Escape_interior']) for r in rows]==[
        (4,12,5),(4,16,13),(4,20,25),(4,4,1),(4,4,4),(4,8,5)]
    assert sum(r['N'] for r in rows)==141
    for name,data in [('summary',rows),('sites',sites),('experiment_counts',details)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    d5.g.write(OUT/'summary.json',dict(rows=rows,experiments=details,source_sha256=sources,
        all_displayed_sites_IC_and_Escape_validated=True,d5_endpoint_static_k=2,
        new_d5_IC_trials=3_000_000,new_d5_selected_Escape_trials=30_000,
        d3_evidence_reused=True,unrestricted_global_maximum_claimed=False,
        report_runner_sha256=d5.g.sha(Path(__file__))))
    monkeypatch.setattr(plot,'OUT',OUT)
    plot.draw(cases,'verified_layouts',rows=2,
        note='Clifford/Y-proxy circuit checks passed. New d5 routes transfer the encoded state before Gidney Escape; original endpoint retained.')
    plot.draw(cases[:3],'verified_d3',rows=1,
        note='All shown sites passed parallel IC + selected-winner Escape checks. Prior d3 circuit evidence retained.')
    plot.draw(cases[3:],'verified_d5',rows=1,
        note='New d5 routes physically transfer the cultivated state before the original Gidney Escape; original k = 2 endpoint retained.')
    lines=[
        'd3·d5 규칙 배치의 IC 및 선택 후 Escape 검증 결과',
        '',
        '표시한 모든 자리의 IC와 Escape 연결 검증을 완료했다.',
        'd3: D15=4+12+5=21, D19=4+16+13=33, D23=4+20+25=49.',
        'd5: D15=4+4+1=9, D19=4+4+4=12, D23=4+8+5=17. 순서는 코너·변·내부.',
        '위치 분류는 d5의 확장된 footprint 중심이 아니라 초기 injection seed의 경계 접촉을 기준으로 했다. 원래 네 코너에서 시작하는 d5는 모두 코너로 센다.',
        '기준: 코너 네 곳 유지, 등간격 변 배치의 최대 개수, 그 안에서 균일 내부 격자의 최대 개수, 이후 여백·방향의 결정적 동률 처리.',
        '이 수치는 명시적으로 검색한 규칙 배치군의 결과다. 모든 비규칙 배치와 모든 Escape 설계를 포함한 전역 최대 증명은 아니다.',
        '내부 검색 범위: 여덟 회전·반사 방향, 수평 피치 footprint 폭..폭+4, 수직 피치 1..높이+3, 가능한 행 이동과 위상을 열거했다. d3는 이전 검증 배치를 유지했다.',
        '',
        'd5 새 Escape:',
        '- 기존 direct graft가 검증된 자리는 해당 회로를 유지했다.',
        '- 추가 자리는 실제로 배양된 d5 상태를 최근접 RZ-CX-MX 회로로 옮긴 후 원본 Gidney graft/ablation에 연결했다. 이동 측정 기록으로 Pauli frame을 추적한다.',
        '- 이 경로는 원래 IC 자리에서 직접 graft하는 경로와 다르다. 성공 상태를 다시 준비하지 않으며, 상태 이동 전후 signed X/Y/Z 채널을 검증했다.',
        '- 원본 Gidney Escape suffix의 물리 연산을 그대로 유지하는지 독립 비교했다. 최종 stabilizer 집합과 정적 k=2 구조도 원본 d5와 동일하다.',
        '- 추가 이동 시간과 잡음 비용이 포함되므로 원본 direct Escape와 동일한 비용이라고 주장하지 않는다. 완전한 회로 거리 5 보존의 증명은 별도 문제이며, 이번 검사는 모든 단일 오류에 대한 검사다.',
        '- 새 d5 상태 이동은 각 경로에서 31~83개의 병렬 이동 층을 추가한다. 한 층은 RZ, CX, MX의 세 tick이다. 원시 hop 수와 층 수는 experiment_counts에 기록했다.',
        '',
        '검증: IC full support 비중첩·chunk flow·실제 병렬 회로, 전체 signed X/Y/Z 채널, 최근접 CX·동시 충돌·하드웨어 포함, 무잡음 256회, 모든 단일 오류 DEM 항.',
        '전체 병렬 회로의 모든 승자 분기에서 패자 Reset, 실제 승자 상태 유지, 단독 회로와 투영 DEM 확률 일치(1e-12), 교차 IC 오류 항 부재를 확인했다.',
        '',
        '새 d5 실험은 각 배치 IC 100만 회와 선택 후 Escape 1만 회다. 두 단계의 샷 수를 혼동하면 안 된다.',
        'p=1e-4, gap>=20, Clifford/Y proxy, 독립 depolarizing 잡음, 이상적·추가 시간 없는 패자 Reset 조건이다.',
        '수락률은 gap 기준으로 남은 비율이며 무오류 출력의 확률과 동일하지 않다. 오류 0회 관측도 오류 확률 0의 증명은 아니다.',
        '',json.dumps(details,ensure_ascii=False,indent=2)]
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    snapshots=OUT/'implementation_sources';snapshots.mkdir(exist_ok=True)
    code_paths=[Path(__file__),Path(d5.__file__),ROOT/'tests/ic_regular_escape_branch_audit_20261207.py',
        ROOT/'code/src/cultiv/_construction/_transported_ic_escape.py',
        ROOT/'tests/test_ic_d5_transport_layout_20261207.py',
        ROOT/'code/src/cultiv/_construction/_restored_d5_boundary_escape.py',
        ROOT/'code/src/cultiv/_construction/_routed_d5_boundary_escape.py',
        ROOT/'code/src/cultiv/_construction/_transported_boundary_escape.py',
        ROOT/'tests/test_ic_edge_first_layout_20261207.py',Path(plot.__file__)]
    manifest={}
    for p in code_paths:
        shutil.copyfile(p,snapshots/p.name);manifest[str(p.relative_to(ROOT))]=d5.g.sha(p)
    d5.g.write(OUT/'implementation_manifest.json',manifest)
    assert sources=={p:d5.g.sha(ROOT/p) for p in sources}
