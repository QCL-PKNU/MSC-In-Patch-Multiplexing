"""Consolidate actual adaptive outcomes, capacity scope, and source integrity."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cultiv import ic_distance_comparison as cmp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_operational_report():
    repair=json.loads((ROOT/'code/docs/escape_postselection_fix_20261125/report.json').read_text())
    for name,digest in repair['source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    for name,digest in repair['baseline_circuit_hashes'].items():
        assert hashlib.sha256((ROOT/'code/docs/escape_postselection_fix_20261125/baseline'/name).read_bytes()).hexdigest()==digest
    rows=[]
    files=[]
    for d in (3,5):
        for D in (15,19,23):
            stem=f'd{d}_D{D}_operational'
            if d==5 and (OUT/f'd5_D{D}_best_operational.json').exists():
                stem=f'd5_D{D}_best_operational'
            if d==5 and (OUT/f'd5_D{D}_final_operational.json').exists():
                stem=f'd5_D{D}_final_operational'
            path=OUT/(stem+'.json')
            r=json.loads(path.read_text())
            assert r['completed'] and r['shots']==10000
            shots=np.load(OUT/(stem+'_shots.npz'))
            keep=shots['kept']&(shots['gaps']>=20)
            assert int(keep.sum())==r['gap20_accepted']
            assert int((keep&shots['errors']).sum())==r['gap20_errors']
            assert int(shots['passes'].any(axis=0).sum())==r['at_least_one_IC_passed']
            assert len(shots['winners'])==r['shots']
            for i,w in enumerate(shots['winners']):
                assert (w>=0)==shots['passes'][:,i].any()
                if w>=0:assert shots['passes'][w,i]
            assert r['allocation_qubits']==len(cmp.existing_allocation(D))
            r['individual_IC_acceptance_observed']=float(shots['passes'].mean())
            r['any_IC_acceptance_observed']=r['at_least_one_IC_passed']/r['shots']
            r['global_capacity_upper_bound']=({15:30,19:48,23:70} if d==3 else {15:9,19:15,23:23})[D]
            rows.append(r);files.extend([path,OUT/(stem+'_shots.npz')])
    audits=[json.loads((OUT/name).read_text()) for name in (
        'd5_first_graft_audit.json','d5_first_graft_D19_audit.json','d5_first_graft_D23_audit.json')]
    used_audit_paths=sorted({p for r in rows if r['d']==5
        for p in r.get('packing',{}).get('audits',{}).values()})
    used_audits=[json.loads((ROOT/p).read_text()) for p in used_audit_paths]
    assert all(r['physical_and_single_fault_gates_passed'] and
        r['complete_channel']['quantum_channel_preserved'] for r in used_audits)
    files.extend(ROOT/p for p in used_audit_paths)
    files.extend(OUT/name for name in (
        'd3_audited_isometry_capacity.json','d5_same_hardware_graft_search.json',
        'd5_extended_graft_search.json','d5_extended_audit_summary.json',
        'd5_larger_hardware_graft_search.json','final_code_rank_diagnosis.json'))
    assert all(r['physical_and_single_fault_gates_passed'] for r in audits)
    result=dict(status='finite_family_operational_comparison',
        requested_global_maximum_proven=False,
        acceptance_definition='all attempted trials; actual parallel IC, uniform passing winner, same-site Escape, decoder postselection and gap>=20',
        unchanged_hardware=[dict(D=D,physical_qubits=len(cmp.existing_allocation(D))) for D in (15,19,23)],
        p=.0001,gap=20,simulation='Clifford/Y proxy, not a non-Clifford T-state fidelity estimate',
        d5_reference_final_k2_explicitly_approved=True,
        previous_repaired_sources_unchanged=True,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'code/src').rglob('*')) if p.is_file() and p.suffix in ('.py','.json')},
        validation_commands=[
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_d3_operational_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_graft_extended_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_graft_extended_audit_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_graft_larger_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_d5_best_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_d5_final_20261126.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_ic_distance_d5_final19_20261126.py',
            './collab.sh check pytest --target tests/test_ic_distance_operational_report_20261126.py'],
        results=rows,first_d5_candidate_audits=audits,selected_d5_type_audits=used_audits,
        limitations=[
            'Capacity is exact over the audited candidate family only; arbitrary newly designed Escape sites were not exhausted.',
            'Global bounds use proven IC-only upper bounds; an IC packing is not automatically Escape-capable.',
            'Capacity bounds assume unchanged unitary IC footprints, disjoint full IC supports, and integer square-lattice isometries.',
            'd3 interior uses the existing three-sided 3/3/2 schedule. d5 candidates use direct graft growth 5 plus final 2 rounds; third-interface attachment is not certified.',
            'Same hardware and noise do not imply equal Escape schedules or equal latency.',
            'Finite single-DEM-term tests and sampled logical errors do not prove distance D or T-state fidelity.',
            'Uniform independent depolarizing noise, no crosstalk; ideal zero-duration loser resets; no retry after Escape failure.'],
        evidence_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'operational_report.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'operational_comparison.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow(['d','D','physical_qubits','audited_parallel_ICs','global_capacity_upper','shots','accepted_gap20','probability','ci95_low','ci95_high','logical_errors'])
        for r in rows:
            out.writerow([r['d'],r['D'],r['allocation_qubits'],r['parallel_ICs'],r['global_capacity_upper_bound'],
                r['shots'],r['gap20_accepted'],r['probability'],*r['wilson95'],r['gap20_errors']])
    lines=['d3·d5: 동일 하드웨어에서 실제 병렬 IC와 Escape 비교','',
        'p=1e-4, 최종 gap>=20, D=15/19/23, 하드웨어 큐비트=489/761/1097.',
        '각 조건 10000회 실제 병렬 IC 실행 → 실제 통과 후보 중 균등 선택 → 같은 상태를 Escape → 복호 및 gap.',
        'Escape 실패 후 다른 IC로 재시도하지 않는다. 분모는 IC 실패를 포함한 전체 시행 수.',
        '','주의: 아래 병렬 수는 검증된 후보 집합에서 최대다. 모든 가능한 Escape 설계에 대한 전역 최대는 미확정.',
        'd | D | 검증된 병렬 수 | 전역 수용량의 현재 범위 | 최종 수락 | 수락률 (95% Wilson 구간)']
    for r in rows:
        lo,hi=r['wilson95']
        lines.append(f"{r['d']} | {r['D']} | {r['parallel_ICs']} | {r['parallel_ICs']}..{r['global_capacity_upper_bound']} | {r['gap20_accepted']}/{r['shots']} | {100*r['probability']:.2f}% ({100*lo:.2f}..{100*hi:.2f}%)")
    lines.extend(['','d5의 최종 논리 자유도 2는 변경 없는 d5 기준 회로와 같으며 사용자 동의 후 비교했다.',
        'd5 후보는 목표 X/Y/Z 채널, 물리 이웃 게이트, IC 데이터 비초기화, 단일 오류 복호, 승자 분기 DEM 연속성을 검사했다.',
        'd3 내부는 기존 세 면 단계적 접합이다. 이번 d5 후보의 세 번째 면 접합은 검증하지 않았다.',
        '따라서 이 결과는 검증된 두 회로군의 수율 비교이며, 접합 시간·구조까지 통제한 distance만의 효과가 아니다.',
        'Y/Clifford 대리 시뮬레이션이다. 통과율을 T-state 정확도 또는 논리 오류율 개선으로 해석하지 않는다.',
        '기존 소스·회로·결과는 보존했다. 상세 증거와 실행 조건: operational_report.json.'])
    (OUT/'operational_report.txt').write_text('\n'.join(lines)+'\n')
    (OUT/'README.txt').write_text(
        '최신 실제 IC→Escape 비교: operational_report.txt / operational_report.json\n'
        '최종 선택 배치 그림: operational_layouts.png. 수락률 비교: operational_comparison.png.\n'
        'report.txt / report.json 및 comparison_layouts.png는 앞서 수행한 IC-only 밀집 배치 실험이다. Escape 수락률이 아니다.\n'
        'd5_*_operational.json은 첫 4개 병렬 후보 실험이다. d5_*_best_operational.json이 있으면 확장 후보군 최적 배치의 후속 실험이다.\n'
        'd5_*_final_operational.json은 D19·23의 넓은 내부까지 추가 탐색한 최종 후속 실험이다. 존재하면 report가 이를 우선 사용한다.\n'
        '병렬 수는 명시한 후보군 안에서 최대이며, 임의의 새로운 Escape 설계까지 포함한 전역 최대는 미확정이다.\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for d,color in [(3,'#2675b7'),(5,'#dd6633')]:
        r=[r for r in rows if r['d']==d];xs=[x['D'] for x in r]
        axes[0].plot(xs,[x['parallel_ICs'] for x in r],'o-',color=color,label=f'd={d}')
        ys=np.array([100*x['probability'] for x in r])
        ci=np.array([x['wilson95'] for x in r])*100
        axes[1].errorbar(xs,ys,yerr=np.array([ys-ci[:,0],ci[:,1]-ys]),fmt='o-',capsize=4,color=color,label=f'd={d}')
    axes[0].set_title('Maximum within audited candidate family')
    axes[0].set_ylabel('Parallel IC count')
    axes[1].set_title('Final acceptance: Escape and gap >= 20')
    axes[1].set_ylabel('Accepted trials (%)')
    axes[1].set_ylim(min(60,5*np.floor(min(r['wilson95'][0] for r in rows)*20)-5),100)
    for ax in axes:
        ax.set_xlabel('Common hardware size D');ax.set_xticks([15,19,23]);ax.grid(alpha=.25);ax.legend()
    fig.savefig(OUT/'operational_comparison.png',dpi=180)
    fig.savefig(OUT/'operational_comparison.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for r,ax in zip(rows,axes.flat):
        D=r['D'];d=r['d'];allocation=cmp.existing_allocation(D)
        ax.scatter([q.real for q in allocation],[q.imag for q in allocation],s=4,color='#d5d8dc')
        supports=[]
        if d==3:
            for origin in (0j,6+6j,8+0j):
                for turn in range(4):
                    supports.append({D-1+1j**turn*(origin+q-(D-1)) for q in cmp.footprint(3)})
        else:
            packing=r['packing']
            for i in packing['selected']:
                rec=packing['candidates'][i]
                if 'support' in rec:
                    supports.append({complex(*p) for p in rec['support']})
                else:
                    origin=complex(*rec['origin_xy']);axis=complex(*rec['axis_xy'])
                    supports.append({origin+axis*(q.conjugate() if rec['reflected'] else q)
                        for q in cmp.footprint(5)})
        used=set()
        for i,support in enumerate(supports):
            assert support<=allocation and not used&support
            used.update(support)
            ax.scatter([q.real for q in support],[q.imag for q in support],s=14,color=plt.cm.tab20(i%20))
        assert len(supports)==r['parallel_ICs']
        ax.set_title(f'd={d}, D={D}: {len(supports)} parallel ICs')
        ax.set_aspect('equal');ax.set_xlabel('x');ax.set_ylabel('y')
    fig.suptitle('Selected operational layouts: colors mark IC supports; gray marks fixed hardware')
    fig.savefig(OUT/'operational_layouts.png',dpi=180)
    fig.savefig(OUT/'operational_layouts.pdf')
    plt.close(fig)
    (Path(os.environ['COLLAB_METRICS_FILE']).parent/'operational_report.json').write_text(json.dumps(result,indent=2)+'\n')

