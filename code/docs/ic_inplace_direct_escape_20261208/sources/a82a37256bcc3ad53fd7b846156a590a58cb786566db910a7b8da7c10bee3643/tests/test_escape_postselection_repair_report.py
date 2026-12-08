"""Assemble immutable check evidence into the repair report, preserving history."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CHECKS=ROOT/'.collab/checks'
AUDIT=CHECKS/'20261125-232404-031988/pytest-outer-diagnostic'
CORNERS=CHECKS/'20261125-233123-872009/pytest-outer-diagnostic'
EXPERIMENT=CHECKS/'20261125-232404-011893/pytest-outer-diagnostic'
WITNESSES=CHECKS/'20261125-233145-443810/pytest-outer-diagnostic'
DEST=ROOT/'code/docs/escape_postselection_fix_20261125'


def read(path):
    return json.loads(path.read_text())


def test_repair_report():
    assert '22 passed' in (AUDIT/'stdout.log').read_text()
    assert '3 failed' in (AUDIT/'stdout.log').read_text()
    assert '10 passed' in (CORNERS/'stdout.log').read_text()
    assert '10 passed' in (EXPERIMENT/'stdout.log').read_text()
    assert '6 passed' in (WITNESSES/'stdout.log').read_text()
    structures=[read(p) for folder in (AUDIT,CORNERS) for p in sorted(folder.glob('current_structure_*.json'))]
    equivalence=[read(p) for folder in (AUDIT,CORNERS) for p in sorted(folder.glob('repair_equivalence_*.json'))]
    channels=[read(p) for folder in (AUDIT,CORNERS) for p in sorted(folder.glob('current_channel_*.json'))]
    faults=[read(p) for p in sorted(AUDIT.glob('current_faults_*.json'))]
    accept=[read(p) for p in sorted(AUDIT.glob('repair_acceptance_*.json'))]
    experiments=[read(EXPERIMENT/f'experiment_D{D}.json') for D in (15,19,23)]
    witnesses=[read(WITNESSES/f'accepted_error_witness_edge_D{D}.json') for D in (19,23)]
    assert len(structures)==36
    assert len(equivalence)==len(channels)==len(faults)==len(accept)==9
    assert all(r['passed'] for r in structures)
    assert all(r['physical_gates_and_observable_identical'] and r['detector_rowspace_identical'] for r in equivalence)
    assert all(r['certificate']['quantum_channel_preserved'] for r in channels)
    assert all(r[k]==0 for r in faults for k in (
        'misdecoded','undetected_logicals','opposite_single_term_collisions'))
    for r in accept:
        expected=dict(IC=14,flag_or_initialization=25 if r['kind']=='interior' else 6,
            red_X_or_green_Z=10 if r['kind']=='interior' else 5,extra_logical_pair_rule=1)
        assert r['postselection_counts']==expected
    assert all(r['IC_passes_and_winners_identical_to_previous_100_shots'] for r in experiments)
    assert all(r['all_branch_continuity_audits_passed'] for r in experiments)
    assert all(r['accepted_decoded_errors']==r['gap20_decoded_errors']==0 for r in experiments)
    assert all(s['projected_branch_DEM_matches_standalone'] for r in experiments for s in r['by_site'])
    diagnostic_totals={k:sum(r['diagnostic_counts'][k] for r in accept) for k in (
        'accepted','accepted_errors','gap20_accepted','gap20_errors')}
    assert diagnostic_totals['gap20_errors']==2
    assert sum(r['counts']['gap20_errors'] for r in witnesses)==2
    old_diagnosis=read(ROOT/'code/docs/escape_acceptance_diagnosis_20261125.json')
    before_counts=[dict(D=r['D'],kind=r['kind'],postselection_counts=r['postselection_counts'],
        conditional_escape_acceptance=r['conditional_escape_acceptance']) for r in old_diagnosis['rows']]
    baseline=DEST/'baseline'
    baseline_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(baseline.glob('*.stim'))}
    assert len(baseline_hashes)==9
    frozen_sources=read(baseline/'source_hashes.json')
    unchanged_boundary='code/src/cultiv/_construction/_anchored_matchable.py'
    assert hashlib.sha256((ROOT/unchanged_boundary).read_bytes()).hexdigest()==frozen_sources[unchanged_boundary]
    source_paths=(
        'code/src/cultiv/_construction/_escape_measurement_records.py',
        'code/src/cultiv/_construction/_anchored_graft.py',
        'code/src/cultiv/_construction/_staged_three_boundary.py',
        'code/src/cultiv/direct_graft_escape.py')
    for name in source_paths:
        p=DEST/'repaired_sources'/(name+'.txt')
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((ROOT/name).read_bytes())
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_paths}
    evidence_paths=[p for folder in (AUDIT,CORNERS,EXPERIMENT,WITNESSES)
                    for p in sorted(folder.glob('*')) if p.is_file()]
    row=dict(status='size_dependent_escape_over_postselection_repaired_and_finite_family_verified',
        scope='d1=3; D=15,19,23; 4 corners,4 edges,4 staged interiors at implemented coordinates',
        cause='auto flow solving after new-data reset selected empty check records; first-round surface syndromes became unclassified -9 discard flags',
        fix='use actual check measurement records solved before data initialization; preserve their original basis and color and repeated-round endpoints',
        physical_gates_changed=False,decoder_rules_changed=False,gap_threshold_changed=False,
        original_IC_protocol_changed=False,all_detector_information_preserved=True,
        previously_saved_results_preserved=True,
        source_hashes=source_hashes,
        baseline_circuit_hashes=baseline_hashes,
        before_repair_diagnostics=before_counts,
        post_test_source_cleanup='helper docstring clarified and unused import removed; no executable behavior changed',
        test_harness_correction='three corner snapshot comparisons initially failed on text-rounded detector centroids; physical operations and rowspace passed; exact serialized text and original reference comparisons passed on rerun',
        validation_commands=[
            './collab.sh check pytest-outer-diagnostic --target tests/test_escape_postselection_repair.py --target tests/test_escape_measurement_records.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_repaired_capacity_experiment.py',
            './collab.sh check pytest-outer-diagnostic --target tests/test_repaired_escape_error_witness.py'],
        structures=structures,equivalence=equivalence,logical_channels=channels,
        single_fault_audits=faults,single_DEM_terms=sum(r['single_dem_terms'] for r in faults),
        single_DEM_terms_kept=sum(r['kept'] for r in faults),
        diagnostic_acceptance=accept,diagnostic_totals=diagnostic_totals,
        diagnostic_DEM_shots=sum(r['diagnostic_DEM_shots'] for r in accept),
        actual_100_shot_experiments=experiments,multifault_error_witnesses=witnesses,
        raw_evidence_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in evidence_paths},
        limitations=['Clifford/Y proxy, not a direct non-Clifford T-state fidelity simulation',
                     'finite supported sites, not arbitrary-coordinate Escape or maximum geometric packing',
                     'single-DEM-term audit and finite samples, not an exhaustive fault-distance proof',
                     'interior retains the previously verified staged 3/3/2 physical schedule',
                     'two accepted gap>=20 multi-fault logical errors occurred in 180000 separate DEM samples'])
    (DEST/'report.json').write_text(json.dumps(row,indent=2)+'\n')
    with (DEST/'comparison.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow(['D','parallel_ICs','shots','p','before_gap20_accepted','after_gap20_accepted','after_gap20_errors'])
        for r in experiments:
            out.writerow([r['D'],r['sites'],r['shots'],.0001,r['previous_acceptance'],r['gap20_accepted'],r['gap20_decoded_errors']])
    lines=[
        'Escape postselection 수정 및 검증 보고서',
        '',
        '결론: D가 커질수록 변·내부 Escape의 일반 surface-code syndrome이 대량의 강제 폐기 조건으로 바뀌던 구현 오류를 수정했다.',
        '원인: 새 데이터 초기화까지 포함한 회로에서 auto flow를 풀면 일부 stabilizer의 실제 첫 측정 기록 대신 빈 기록을 택했다.',
        '이로 인해 첫 측정이 다음 라운드와 올바르게 연결되지 않고, 별도의 미분류 -9 폐기 조건으로 남았다.',
        '수정: 초기화 이전의 실제 측정 라운드에서 각 check의 기록을 얻어 성장 및 코드 전환에 연결했다.',
        '물리 연산, IC, decoder의 선택적 postselection 규칙, doublet/MWPM, gap 기준은 바꾸지 않았다.',
        '수정 전후의 전체 detector 측정식이 생성하는 GF(2) 공간이 같음을 검증했다. 검출 정보는 버리지 않았다.',
        '',
        '검증 범위: d1=3, D=15/19/23, 각 D의 코너4+변4+내부4 = 총36개 배치.',
        '36개 물리구조 검사, 9개 전체 Escape X/Y/Z 논리 채널 검사, 411823개 단일 DEM 오류 항 검사를 통과했다.',
        '단일 오류 중 수락된 400204개에서 오복호 0, 단일 미검출 논리 오류 0, 동일 syndrome/반대 논리값 단일 항 쌍 0.',
        '실제 병렬 IC 후 선택한 36개 branch의 DEM이 해당 단독 회로와 일치했다.',
        '',
        '동일 seed, p=1e-4, 12개 병렬 IC, 각 D 100회, gap>=20 최종 수락:',
        'D | 수정 전 | 수정 후 | 수락 결과 논리 오류',
    ]
    for r in experiments:
        lines.append(f"{r['D']} | {r['previous_acceptance']}/100 | {r['gap20_accepted']}/100 | {r['gap20_decoded_errors']}")
    lines.extend([
        'IC 통과 집합과 선택된 winner는 이전 300회와 모두 동일했다. 각 D에서 IC 1개 이상 통과는 100/100.',
        '12는 현재 지원하는 위치 집합의 개수이며, 패치의 최대 기하학적 수용량이라는 뜻이 아니다.',
        '',
        '별도 20000 DEM 표본/조건에서 IC 통과를 조건으로 한 Escape 수락률 (gap 적용 전):',
        '위치 | D15 | D19 | D23',
    ])
    for kind in ('corner','edge','interior'):
        rows=[next(r for r in accept if r['kind']==kind and r['D']==D) for D in (15,19,23)]
        lines.append(kind+' | '+' | '.join(f"{100*r['conditional_escape_acceptance']:.2f}%" for r in rows))
    lines.extend([
        '',
        'Escape 강제 폐기 detector 수(IC 14개 제외):',
        'corner: 수정 전 12/12/12 → 수정 후 12/12/12',
        'edge: 수정 전 115/181/263 → 수정 후 12/12/12',
        'interior: 수정 전 136/202/284 → 수정 후 36/36/36',
        '초기화/flag -9 부분은 edge 109/175/257 → 6/6/6, interior 125/191/273 → 25/25/25.',
        '내부의 추가 국소 flag와 선택적 postselection은 유지했다. D에 비례해 증가하던 비국소 폐기가 제거됐다.',
        '',
        '오류 관측을 숨기지 않은 추가 결과:',
        '180000개의 별도 DEM 표본에서 gap 전 수락 158807개 중 논리 오류 10개.',
        'gap>=20 수락 158723개 중 논리 오류 2개(edge D19와 D23 각1).',
        '해당 사건의 실제 DEM 오류 조합, syndrome, 논리값, 예측값, gap을 별도 재현해 저장했다.',
        '따라서 무오류 또는 모든 다중 오류 교정을 주장하지 않는다. 100회 실험의 0오류와 대량 표본의 결과를 구분한다.',
        '',
        '비교 테스트 보정: corner의 저장 텍스트는 detector 중심 좌표를 반올림하므로 객체 직접 비교 3건이 처음 실패했다.',
        '물리 연산·검출 공간 검사는 이미 통과했다. 저장 텍스트의 정확한 일치 및 원본 corner 회로 비교로 보정해 3건 모두 재검증했다.',
        '초기 실패 로그와 모든 기존 결과를 보존했다.',
        '',
        '한계: Y/Clifford 대리 시뮬레이션, 현재 지원 좌표의 유한 검증, 최종 distance D 또는 T-state infidelity의 증명이 아님.',
        '내부의 검증된 단계적 3/3/2 회로는 그대로 사용했다.',
        '상세 수치·신뢰구간·shot 기록·source hash·재현 명령·raw log hash: report.json.',
    ])
    (DEST/'report.txt').write_text('\n'.join(lines)+'\n')
