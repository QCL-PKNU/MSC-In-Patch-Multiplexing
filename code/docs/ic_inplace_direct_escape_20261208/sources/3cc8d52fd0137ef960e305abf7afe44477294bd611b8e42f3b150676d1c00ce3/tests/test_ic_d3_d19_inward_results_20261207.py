"""Publish independently reconciled results for the repaired d3/D19 layout."""
from collections import Counter
from pathlib import Path
import csv
import math

import numpy as np

import test_ic_d3_d19_inward_20261207 as fix
import test_ic_regular_escape_results_20261207 as aggregate
import test_ic_verified_layout_plot_20261207 as plot


def wilson(k,n):
    z=1.959963984540054
    a=k/n
    center=(a+z*z/(2*n))/(1+z*z/n)
    delta=z*math.sqrt(a*(1-a)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-delta,center+delta]


def test_reconciled_results_and_figures(monkeypatch):
    plan=fix.g.read(fix.OUT/'plan.json')
    assert plan['source_sha256']=={p:fix.g.sha(fix.ROOT/p) for p in plan['source_sha256']}
    previous=fix.g.read(fix.v.LAYOUTS/'d3_D19.json')
    revised=fix.g.read(fix.LAYOUTS/'d3_D19.json')
    before={s['index'] for s in previous['layout']['selected']}
    after={s['index'] for s in revised['layout']['selected']}
    assert len(before & after)==17 and len(before-after)==len(after-before)==16
    assert previous['interior']['selected']==revised['interior']['selected']
    assert previous['corners']==revised['corners']
    assert previous['edges']['end_gaps']==revised['edges']['end_gaps']==[1,1]
    assert previous['edges']['pitch']==revised['edges']['pitch']==3
    screening={x['job']:x for x in plan['screening']}
    assert all(screening[s['job']]['maximum_directional_width']==3
               for s in previous['edges']['selected'])
    assert all(screening[s['job']]['contained_reference_sizes']
               for s in revised['edges']['selected'])
    rows=[];sites=[];cases=[];sources={}
    for d,D in fix.v.CASES:
        with monkeypatch.context() as m:
            if (d,D)==(3,19):
                m.setattr(fix.v,'LAYOUTS',fix.LAYOUTS)
                m.setattr(aggregate,'OLD',fix.OUT)
                folder=fix.OUT/'d3_D19'
            else:
                folder=(fix.PRIOR if d==3 else fix.OLD)/f'd{d}_D{D}'
            row,ss,layout,branch=aggregate.aggregate(d,D,folder)
            lp=fix.v.LAYOUTS/f'd{d}_D{D}.json'
            for p in (lp,folder/'branch_validation.json',folder/'branch_trials.npz'):
                sources[str(p.relative_to(fix.ROOT))]=fix.g.sha(p)
        rows.append(row);sites.extend(ss)
        counts=Counter(s['location'] for s in ss if s['Escape_passed'])
        selected=[dict(s,location=x['location']) for s,x in zip(layout['layout']['selected'],ss)
                  if x['Escape_passed']]
        used=set()
        for s in selected:
            qs=fix.g.support(s)
            assert not used & qs
            used.update(qs)
        assert used <= {complex(*q) for q in layout['allocation_xy']}
        cases.append(dict(d=d,D=D,counts={k:counts[k] for k in plot.KINDS},
                          sites=selected,allocation_xy=layout['allocation_xy']))
    assert [r['Escape_validated'] for r in rows]==[21,33,49,4,8,5]
    assert sum(len(c['sites']) for c in cases)==120
    r=rows[1]
    assert (r['Escape_corner'],r['Escape_edge'],r['Escape_interior'])==(4,16,13)
    assert r['Escape_unresolved']==0 and r['tested_Escape_trials']==r['branch_trials']==10000
    ic=fix.g.read(fix.OUT/'d3_D19/ic_million.json')
    assert ic['shots']==1_000_000 and ic['parallel_ICs']==33
    summary=dict(repaired_case=r,all_cases=rows,
        IC_shots=ic['shots'],individual_IC_acceptance=ic['individual_acceptance'],
        shots_with_any_IC_pass=ic['at_least_one_passed'],
        final_acceptance_wilson95=wilson(r['accepted_trials'],r['tested_Escape_trials']),
        conditional_logical_error_wilson95=wilson(r['accepted_errors'],r['accepted_trials']),
        unchanged_hardware=ic['allocation_qubits'],active_IC_qubits=ic['active_qubits'],
        unchanged_corners_and_interior=17,replaced_edge_sites=16,
        d5_original_k2_kept=True,other_five_cases_reused=True,
        new_final_Escape_trials=10000,new_parallel_IC_trials=1_000_000,
        source_sha256=sources,report_runner_sha256=fix.g.sha(Path(__file__)))
    fix.g.write(fix.OUT/'summary.json',summary)
    for name,data in [('summary',rows),('sites',sites),('verified_sites',[s for s in sites if s['Escape_passed']])]:
        with (fix.OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    figures=fix.OUT/'figures';figures.mkdir(exist_ok=True)
    monkeypatch.setattr(plot,'OUT',figures)
    plot.draw(cases,'verified_layouts',rows=2,
              note='d3 / D = 19 edge orientations revised. Same hardware and coordinate scale. d5 retains the original k = 2 endpoint.')
    plot.draw(cases[:3],'verified_d3',rows=1,
              note='D = 19 edge orientations revised; corners and interior retained. Same hardware and coordinate scale. All shown ICs have validated Escape.')
    text=[
        'd3 / D=19 안쪽 Escape 배치 수정 결과',
        '',
        '같은 785개 물리 큐비트 하드웨어. 코너 4개, 변 16개(변마다 4개), 내부 13개: 총 33개.',
        '코너 4개와 내부 13개는 그대로 유지하고 변 16자리의 IC 방향을 변경했다. IC 전체 지지집합은 서로 겹치지 않는다.',
        '변 배치: C4 회전 반복, 피치 3, 두 끝의 투영 여백 1/1. 내부는 균일 격자 규칙을 유지한다.',
        '배치 선택에 실제 Gidney 중간 Escape 영역의 하드웨어 포함 여부를 사전 필터로 추가했다.',
        '이 필터는 회로 인증을 대체하지 않으며, 선택된 모든 자리에서 아래 검증을 별도로 수행했다.',
        '',
        '검증:',
        '- 33자리 IC chunk의 stabilizer flow, 데이터+측정 보조 큐비트 비중첩, 실제 병렬 회로 검사.',
        '- 기존 성공 회로의 원자료·회로 해시 확인, 신규 회로의 signed X/Y/Z 채널, 무잡음 256회, 모든 단일 오류 DEM 항 검사.',
        '- 전체 33개 IC가 존재하는 회로에서 각 승자의 실제 IC 상태·측정 기록을 Escape에 연결.',
        '- 패자 Reset, 하드웨어 포함, 단독 회로와 투영 DEM 확률 일치(1e-12), IC 간 교차 오류 항 부재.',
        '- 새 경계 변형 분기는 원본 IC+Gidney graft/ablation 물리 접두열을 그대로 유지.',
        '',
        f"IC 실험: {ic['shots']:,}회. 적어도 하나 통과 {ic['at_least_one_passed']:,}회. 개별 IC 평균 통과율 {ic['individual_acceptance']:.8%}.",
        f"최종 선택+Escape 실험: {r['branch_trials']:,}회. gap>=20 수락 {r['accepted_trials']:,}회 ({r['overall_final_acceptance']:.4%}). 수락된 논리 오류 {r['accepted_errors']}회.",
        f"최종 수락률 Wilson 95% 구간: {summary['final_acceptance_wilson95']}.",
        'IC 100만 회와 최종 Escape 1만 회는 서로 다른 실험 단계이며 혼동하면 안 된다.',
        '',
        '범위: Clifford/Y proxy, 독립 depolarizing p=1e-4, gap>=20, 이상적·추가 시간 없는 패자 Reset.',
        '노이즈 없는 상태 보존과 단일 오류 검사를 통과해도 모든 잡음 실현에서 오류 없는 magic state를 보장하지 않는다.',
        '중간 surface-code 축소/성장과 추가 라운드가 있다. 전 구간 코드 거리 19 또는 원본과 동일한 비용·오류율을 주장하지 않는다.',
        '다른 5개 d/D 조건은 이전 검증 결과를 유지했다. d5의 k=1 대안은 포함하지 않았다.',
        '배치 수의 최대성은 탐색한 규칙 배치·회로군 범위이며 가능한 모든 Escape 설계의 전역 최대 증명은 아니다.',
    ]
    (fix.OUT/'report.txt').write_text('\n'.join(text)+'\n')
    assert sources=={p:fix.g.sha(fix.ROOT/p) for p in sources}
