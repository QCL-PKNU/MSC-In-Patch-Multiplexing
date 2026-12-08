"""Freeze feasible circuits, executed-shot evidence and exact capacity bounds."""
import csv
import json
import os
from pathlib import Path
import stim
from cultiv.ic_capacity import (
    existing_allocation,enumerate_placements,order,parallel_prefix,
    audit_parallel_ic,digest,
)
from test_ic_capacity_layout_20261126 import plot_packings


def test_export_report():
    root=Path(__file__).resolve().parents[1];checks=root/'.collab/checks'
    out=root/'code/docs/ic_capacity_20261126';out.mkdir(parents=True,exist_ok=True)
    log=Path(os.environ['COLLAB_METRICS_FILE']).parent
    covers=json.loads((checks/'20261126-100433-004978/pytest/dual_covers.json').read_text())
    rows=[];packings=[];sources=[]
    for D,certificate in zip([15,19,23],covers):
        available=existing_allocation(D);candidates=enumerate_placements(available)
        weights=certificate['weights'];scale=certificate['scale']
        assert len(weights)==len(available)
        weight={q:w for q,w in zip(sorted(available,key=order),weights)}
        assert all(isinstance(w,int) and w>=0 for w in weights)
        assert all(sum(weight[q] for q in support)>=scale for _,support in candidates)
        upper=sum(weights)//scale
        name='20261126-095728-327441/pytest-outer-diagnostic/packing_D15.json' if D==15 else f'20261126-100044-479553/pytest-outer-diagnostic/symmetric_D{D}.json'
        best_path=checks/name;best=json.loads(best_path.read_text())
        proof_sources=[str(checks/'20261126-100433-004978/pytest/dual_covers.json')]
        # Only the recorded original candidate enumeration is used.
        for prefix in ['refined','local','scip','enlarge']:
            for path in checks.glob(f'20261126-*/pytest*/{prefix}_D{D}.json'):
                r=json.loads(path.read_text())
                if r.get('upper_bound') is not None and not r.get('symmetry_fold'):
                    if r['upper_bound']<upper:upper=r['upper_bound'];proof_sources.append(str(path))
                if r['lower_bound']>len(best['placements']):best=r;best_path=path
        for path in checks.glob(f'20261126-*/pytest*/sat_D{D}_target*.json'):
            r=json.loads(path.read_text())
            if r.get('sat') is False:
                if r['upper_bound']<upper:upper=r['upper_bound'];proof_sources.append(str(path))
            if r.get('sat') is True and r['lower_bound']>len(best['placements']):best=r;best_path=path
        n=len(best['placements']);assert n<=upper
        ideal,_,_=parallel_prefix(best)
        cache=checks/('20261126-100140-537279/pytest/pilot_execution_D15.json' if D==15 else f'20261126-100815-415423/pytest/execution_D{D}.json')
        audit=json.loads(cache.read_text())
        if audit['ideal_circuit_sha256']==digest(ideal):
            cache_name='pilot_D15' if D==15 else f'D{D}'
            noisy=stim.Circuit((cache.parent/f'{cache_name}_noisy.stim').read_text())
            assert digest(noisy)==audit['noisy_circuit_sha256']
            execution_source=str(cache)
        else:
            audit,ideal,noisy=audit_parallel_ic(best,shots=20000,p=.0001,seed=202611260000+D)
            execution_source=str(log/f'new_execution_D{D}.json')
            Path(execution_source).write_text(json.dumps(audit,indent=2)+'\n')
        assert audit['parallel_ICs']==n
        assert audit['per_wire_noisy_operation_trace_matches_standalone']
        assert audit['each_projected_DEM_matches_standalone']
        for suffix,circuit in [('ideal',ideal),('noisy',noisy)]:
            (out/f'D{D}_{suffix}.stim').write_text(str(circuit))
        (out/f'D{D}_packing.json').write_text(json.dumps(best,indent=2)+'\n')
        (out/f'D{D}_execution.json').write_text(json.dumps(audit,indent=2)+'\n')
        (out/f'D{D}_integer_upper_certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
        rows.append(dict(D=D,d1=3,allocated_qubits=len(available),verified_parallel_ICs=n,
            global_upper_bound=upper,maximum_proven=n==upper,active_IC_qubits=15*n,
            parallel_ticks=audit['parallel_ticks'],noise_p=audit['p'],shots=audit['shots'],
            IC_attempts=audit['IC_attempts'],IC_passes=audit['IC_passes'],
            mean_individual_IC_acceptance=audit['mean_individual_IC_acceptance'],
            at_least_one_IC_passed=audit['at_least_one_IC_passed'],
            all_ICs_passed=audit['all_ICs_passed']))
        sources.append(dict(D=D,packing_source=str(best_path),execution_source=execution_source,upper_bound_sources=proof_sources))
        packings.append(best)
    with (out/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    optimization_runs=[]
    for prefix in ['packing','symmetric','refined','local','enlarge','scip','sat','clique_cover']:
        for path in sorted(checks.glob(f'20261126-*/pytest*/{prefix}_D*.json')):
            data=json.loads(path.read_text())
            if data.get('D') not in (15,19,23):continue
            fields=('D','lower_bound','upper_bound','restricted_symmetry_upper_bound','restricted_upper_bound',
                    'solver_status','solver_message','sat','target','elapsed_seconds')
            optimization_runs.append(dict(path=str(path),**{k:data[k] for k in fields if k in data}))
    report=dict(date='2026-11-26',scope='IC-only synchronous execution and finite geometry packing',
        allocation='unchanged union of qubits in the previous twelve-site corner/edge/staged-interior hardware, including its existing protrusions',
        candidate_definition='all integer translations, four rotations and reflections of the unchanged 15-qubit d1=3 IC; entire footprints pairwise disjoint',
        noise_model='existing gen.NoiseModel.uniform_depolarizing(1e-4), applied after merging IC circuits; idle errors included; crosstalk absent',
        simulation='existing Clifford/Y proxy; no new T-state fidelity or Escape claim',
        extra_padding=0,extra_hardware_qubits=0,rows=rows,sources=sources,optimization_runs=optimization_runs,
        bound_certificate='nonnegative integer weight on each allocated qubit; every enumerated placement has weight >= scale; total weight // scale bounds the number of disjoint ICs',
        validation=['all physical CX nearest-neighbor and contained within one IC','no simultaneous CX qubit collisions',
            'every active wire has exactly the same gates, idle noise, gate noise and operation ordering as mapped standalone IC',
            'every projected detector-error model, including its local observable, equals standalone exactly',
            'no detector-error mechanism couples two ICs','256 noiseless shots per layout have no detector events',
            '20000 actual noisy synchronous-circuit shots per layout'],
        limitations=['upper bound differing from a feasible count means the absolute maximum remains unproven',
            'newly packed sites have no Escape verification in this task; existing twelve-site Escape support is unchanged',
            'all-success in finite trials is not a statement of probability exactly one',
            'capacity depends on the stated finite hardware set and unchanged independent IC circuit; arbitrary new exterior qubits are excluded',
            'layout colors identify IC membership, not stabilizer color or Pauli type'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    plot_packings(packings,out)
    lines=['d1=3 IC 병렬 수용량 분석 (2026-11-26)','',
        '기존 공통 하드웨어의 물리 큐비트 집합 안에서 IC 전체 15개 큐비트가 겹치지 않게 배치했다.',
        '허용된 기존 코너·변 돌출부를 포함하며 새로운 외부 큐비트나 추가 padding은 사용하지 않았다.',
        '정수 좌표 이동, 90도 회전, 반사를 모두 후보에 포함했다. crosstalk은 가정하지 않았다.','',
        'D | 확보된 큐비트 | 실행 검증한 IC 수 | 최대값 상한 | 개별 IC 수락률 | 하나 이상 수락 / 20,000',
        *[f"{r['D']} | {r['allocated_qubits']} | {r['verified_parallel_ICs']} | {r['global_upper_bound']} | {r['mean_individual_IC_acceptance']:.6%} | {r['at_least_one_IC_passed']}" for r in rows],
        '', '검증한 수와 상한이 다르면 수학적으로 최대라고 확정하지 않은 것이다.',
        '상한의 기본 증거는 모든 후보 배치에 대해 직접 검산한 정수 가중치 증명이다.',
        '대칭 제한 탐색으로 얻은 상한을 일반 배치의 상한으로 사용하지 않았다.',
        '', '실행 검증:',
        '- 기존 p=1e-4 uniform_depolarizing 모델을 병합한 실제 회로에 적용했다. 유휴 잡음을 포함한다.',
        '- 모든 IC가 동일한 41 TICK 안에서 실행된다. 물리 큐비트 공유, CNOT 충돌, 비국소 CNOT이 없다.',
        '- IC별 실제 연산·잡음의 전체 순서와 오류 모델이 단독 IC와 정확히 동일함을 확인했다.',
        '- 각 배치 256회 무잡음 실행의 detector event는 0개이다.',
        '- 각 배치 20,000회 잡음 실행. IC 개별 실패는 정상적인 확률적 postselection이며 배치 충돌이 아니다.',
        '- 기존 Clifford/Y 대체 시뮬레이션 기준이다. 새로운 T-state fidelity를 측정한 것이 아니다.',
        '', '범위:',
        '이번 작업은 IC 단계이다. 새 배치의 모든 좌표에서 Escape가 검증됐다는 뜻이 아니다.',
        '기존 코너·변·내부 12개 위치의 Escape 구현은 변경하지 않았다.',
        '', '파일:',
        '- known_layouts.svg / .png: 실제 회로에서 추출한 위치와 CNOT 연결. 색은 IC 구분이며 stabilizer 색이 아니다.',
        '- D*_packing.json: 원점, 회전, 반사 및 모든 실제 IC 큐비트 좌표.',
        '- D*_ideal.stim / D*_noisy.stim: 재현 가능한 전체 병렬 IC 회로.',
        '- D*_execution.json: 모든 IC별 수락 횟수와 회로 hash.',
        '- D*_integer_upper_certificate.json: 정수 연산으로 검산 가능한 수용량 상한.',
        '- report.json / summary.csv: 원본 검증 로그 위치와 수치.',
        '', '재현: ./collab.sh check pytest --target tests/test_ic_capacity_report_20261126.py',
        '추가 최적화 진단은 test_ic_capacity_search/refine/symmetric/local_search/enlarge/clique_ipm/sat/scip_20261126.py를 개별 target으로 실행한다.',
        '선택적 solver: python-sat==1.9.dev25 (/tmp/ic-capacity-sat-20261126), pyscipopt==6.3.0 (/tmp/ic-capacity-scip-20261126).',
        '해당 solver들은 /tmp에만 설치했으며 프로젝트 실행 의존성을 변경하지 않았다.','']
    (out/'report.txt').write_text('\n'.join(lines))
    (log/'export_summary.json').write_text(json.dumps(report,indent=2)+'\n')
