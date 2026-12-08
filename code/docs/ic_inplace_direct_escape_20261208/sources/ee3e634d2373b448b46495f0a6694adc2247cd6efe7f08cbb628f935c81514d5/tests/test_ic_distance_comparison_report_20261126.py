"""Compile only measured results; unknown Escape yields remain null."""
import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import stim

from cultiv import ic_distance_comparison as cmp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_report():
    old=json.loads((ROOT/'code/docs/ic_capacity_20261126/report.json').read_text())
    old_upper={r['D']:r['global_upper_bound'] for r in old['rows']}
    rows=[]
    packs={}
    for d in (3,5):
        for D in (15,19,23):
            pack=json.loads((OUT/f'd{d}_D{D}_packing.json').read_text())
            result=json.loads((OUT/f'd{d}_D{D}_execution.json').read_text())
            bound=old_upper[D] if d==3 else pack['upper_bound']
            if d==5:
                independent=json.loads((OUT/f'd5_D{D}_independent_packing.json').read_text())
                bound=min(bound,independent['upper_bound'])
                if independent['lower_bound']>pack['lower_bound']:
                    pack=independent
                    result=json.loads((OUT/f'd5_D{D}_independent_execution.json').read_text())
            prefix=f'd{d}_D{D}'+('_independent' if result.get('independent_layout',False) else '')
            ideal=stim.Circuit((OUT/f'{prefix}_ideal.stim').read_text())
            noisy=stim.Circuit((OUT/f'{prefix}_noisy.stim').read_text())
            assert cmp.digest(ideal)==result['ideal_sha256']
            assert cmp.digest(noisy)==result['noisy_sha256']
            assert result['parallel_ICs']==len(pack['placements'])
            assert result['shots']==100000 and result['p']==.0001
            assert result['projected_detector_DEM_equal'] and result['noisy_per_wire_trace_equal']
            assert result['no_cross_IC_noise_mechanisms'] and result['no_simultaneous_CX_collisions']
            used=set()
            for p in pack['placements']:
                support=frozenset(complex(*q) for q in p['support_xy'])
                assert support<=cmp.existing_allocation(D) and not used&support
                frame=cmp.SiteFrame(complex(*p['origin']),1j**p['quarter_turns'],p['reflected'])
                assert support==frozenset(frame(q) for q in cmp.footprint(d))
                used.update(support)
            # Recheck the exported integer upper certificate on all candidates.
            certificate=(json.loads((ROOT/f'code/docs/ic_capacity_20261126/D{D}_integer_upper_certificate.json').read_text())
                         if d==3 else pack.get('integer_cover') or
                         json.loads((OUT/f'd5_D{D}_packing.json').read_text())['integer_cover'])
            weights=dict(zip(sorted(cmp.existing_allocation(D),key=cmp.order),certificate['weights']))
            assert all(isinstance(w,int) and w>=0 for w in weights.values())
            assert all(sum(weights[q] for q in support)>=certificate['scale'] for _,support in cmp.placements(d,D))
            n=len(pack['placements'])
            assert n<=bound<=sum(weights.values())//certificate['scale']
            rows.append(dict(d1=d,D=D,allocated_qubits=len(cmp.existing_allocation(D)),
                achieved_parallel_ICs=n,maximum_upper_bound=bound,maximum_proven=n==bound,
                per_IC_qubits=len(cmp.footprint(d)),prefix_ticks=result['prefix_ticks'],
                individual_acceptance=result['individual_acceptance'],
                individual_wilson95=result['individual_wilson95'],
                trials=result['shots'],at_least_one_IC_passed=result['at_least_one_passed'],
                any_pass_wilson95=result['any_pass_wilson95'],
                all_fail_probability_model=result['all_fail_probability_model'],
                all_fail_probability_model_interval=result['all_fail_probability_model_interval'],
                final_Escape_gap20_probability=None,
                reason='every selectable site needs an in-allocation validated Escape; unavailable for these maximal packings'))
            packs[d,D]=pack
    source_files=['code/src/cultiv/ic_distance_comparison.py','tests/test_ic_distance_comparison_20261126.py',
                  'tests/test_ic_distance_bounds_20261126.py','tests/test_ic_distance_comparison_report_20261126.py',
                  'code/src/cultiv/ic_capacity.py','code/src/cultiv/_construction/_cultivation_stage.py',
                  'code/src/cultiv/_construction/_positioned_escape.py']
    current_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_files}
    repair=json.loads((ROOT/'code/docs/escape_postselection_fix_20261125/report.json').read_text())
    for p,sha in repair['source_hashes'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha
    report=dict(date='2026-11-26',requested_objective_complete=False,
        conditions=dict(D=[15,19,23],hardware_qubits=[489,761,1097],p=.0001,gap=20,new_hardware=0),
        rows=rows,total_new_noisy_parallel_trials=600000,
        statistics='Wilson 95% intervals are individual, not simultaneous; pooled individual IC intervals rely on the verified independent circuit model',
        model_probability='q_all_fail=(1-a)^N; tiny values are model extrapolations from estimated individual acceptance, not directly resolved by 100000 trials',
        output_quality='Clifford/Y proxy; no claim of non-Clifford T-state fidelity',
        final_probability_formula='P_final=P(any IC passes) * P(Escape postselection and gap>=20 | actual selected passing IC)',
        current_d3_supported_12_site_reference=dict(shots_per_D=100,accepted_by_D={'15':89,'19':92,'23':93},
            source='code/docs/escape_postselection_fix_20261125/report.txt',new_measurement=False,
            maximum_geometry_layout=False,warning='not acceptance for the 29/46/68-site packings'),
        d5_reference_escape_allocation=[json.loads((OUT/f'd5_D{D}_escape_allocation.json').read_text()) for D in (15,19,23)],
        unresolved=['d3 exact geometric maxima','d5 D23 exact maximum if the bounds differ',
                    'in-allocation Escape for every selected maximum-packing IC',
                    'final accepted-output probability for maximum packings'],
        next_physical_design=dict(hardware='keep the exact current coordinate set',
            no_assumed_translation_equivalence=True,
            need='new d3/d5 grafts for additional IC positions, physical schedules, complete signed logical-channel and syndrome audits, fault and decoder audits before output sampling',
            unchanged_postselection_and_gap_required=True),
        scientific_sources_match_prior_repair=True,source_sha256=current_hashes)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['동일 하드웨어 d3/d5 IC 비교 — 2026-11-26','',
        '기존 영역 D=15/19/23, 물리 큐비트 489/761/1097개, p=1e-4. 추가 큐비트 0.',
        '각 조건에서 100,000회 실제 병렬 회로 실행. 기존 Clifford/Y 대리 모델.',
        '요청 전체는 미완료: 아래 수락률은 IC 단계이며 최대 배치의 Escape 이후 확률은 아직 없다.','',
        'd | D | 실행한 IC 수 | 최대 상한 | 최대 확정 | 개별 IC 통과율 | 하나 이상 통과 / 100,000']
    for r in rows:
        lines.append(f"{r['d1']} | {r['D']} | {r['achieved_parallel_ICs']} | {r['maximum_upper_bound']} | {r['maximum_proven']} | {r['individual_acceptance']:.6%} | {r['at_least_one_IC_passed']}")
    lines+=['','회로 검사:',
        '- IC 지지 집합의 비중첩, 실제 근접 CX, tick 내 자원 충돌 없음.',
        '- 모든 활성 선의 연산·idle·gate noise 순서가 단독 회로와 정확히 일치.',
        '- 모든 IC 검출기를 유지한 투영 DEM이 단독과 일치하며 교차 IC 오류 기구가 없음.',
        '- d5 열린 IC의 observable 조각은 Escape 없이 비결정적이므로 DEM 분석에서만 제외. 수락 조건에는 원래 사용되지 않음.',
        '- 실제 저장 회로의 observable 조각과 모든 물리 연산은 그대로 보존.',
        '- 별도 무잡음 256회/조건. 실제 IC 수락은 모든 prefix 검출기로 판정.','',
        '독립 모델에서 추정한 전부 실패 확률 (작은 값은 100,000회 직접 관측값이 아님):']
    for r in rows:
        lines.append(f"d{r['d1']} D{r['D']}: (1-a)^N = {r['all_fail_probability_model']:.8g}")
    lines+=['','최종 magic-state 수락률:',
        '- 기존 d3 12위치만: D15 89/100, D19 92/100, D23 93/100 (이전 실험, gap>=20).',
        '- 이는 새 최대 밀도 배치의 최종 수락률이 아니다.',
        '- d3 추가 위치 및 d5 최대 배치의 Escape가 없으므로 그 최종 확률은 미측정.',
        '- 표준 d5 코너 Escape는 각 D/코너에서 현재 영역 밖 6개 큐비트를 요구한다.',
        '- 다른 접합이 불가능하다는 증명이 아니다. 같은 영역을 유지한 새로운 접합 설계가 필요하다.',
        '- 실제 T-state 충실도 또는 정확한 회로 거리 D를 인증하지 않는다.','',
        '재현: ./collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_comparison_20261126.py',
        '독립 상한: ./collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_bounds_20261126.py',
        '보고서: ./collab.sh check pytest --target tests/test_ic_distance_comparison_report_20261126.py','']
    (OUT/'report.txt').write_text('\n'.join(lines))
    fig,axs=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for row,d in enumerate((3,5)):
        for col,D in enumerate((15,19,23)):
            ax=axs[row,col];pack=packs[d,D]
            available=cmp.existing_allocation(D)
            uv=lambda q:((q.real-q.imag)/2,(q.real+q.imag)/2)
            points=np.array([uv(q) for q in available])
            ax.scatter(*points.T,s=4,color='#d0d5dc',zorder=1)
            for j,p in enumerate(pack['placements']):
                points=np.array([uv(complex(*q)) for q in p['support_xy']])
                ax.scatter(*points.T,s=12,color=plt.get_cmap('tab20')(j%20),zorder=2)
            r=next(r for r in rows if r['d1']==d and r['D']==D)
            ax.set_title(f"d={d}, D={D}: N={r['achieved_parallel_ICs']}, upper={r['maximum_upper_bound']}")
            ax.set_aspect('equal');ax.set_xlabel('u');ax.set_ylabel('v')
    fig.suptitle('IC-only feasible packings on identical hardware\nColors identify IC membership; Escape at these sites is not certified',fontsize=13)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'comparison_layouts.{ext}',dpi=180)
    plt.close(fig)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'report_summary.json').write_text(json.dumps(rows,indent=2)+'\n')

