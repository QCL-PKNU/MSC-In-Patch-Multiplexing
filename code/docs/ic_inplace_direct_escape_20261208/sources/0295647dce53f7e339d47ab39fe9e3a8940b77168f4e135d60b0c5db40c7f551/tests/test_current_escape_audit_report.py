"""Collect the current audit with explicit provenance and limited conclusions."""
import hashlib
import json
from pathlib import Path


def test_collect_current_escape_audit():
    root=Path(__file__).resolve().parents[1]
    main=root/'.collab/checks/20261125-165131-980323/pytest-outer-diagnostic'
    corners=root/'.collab/checks/20261125-170006-857362/pytest-outer-diagnostic'
    continuity=root/'.collab/checks/20261125-165508-182324/pytest'
    diagnostic=root/'.collab/checks/20261125-165841-352722/pytest'
    read=lambda p:json.loads(p.read_text())
    sizes=(15,19,23);kinds=('corner','edge','interior')
    structures=[];channels=[];faults=[]
    for kind in kinds:
        for D in sizes:
            for turn in range(4):
                path=(corners if kind=='corner' else main)/f'current_structure_{kind}_D{D}_r{turn}.json'
                row=read(path)
                assert row['passed']
                assert row['grown']['encoded_qubits']==row['final']['encoded_qubits']==1
                assert row['grown']['anticommuting_pairs']==row['final']['anticommuting_pairs']==0
                assert row['ideal_detector_flips']==row['ideal_logical_flips']==0
                assert row['nearest_neighbor_CX'] and row['escape_never_resets_seed']
                row['evidence_path']=str(path.relative_to(root))
                structures.append(row)
            channel=read(main/f'current_channel_{kind}_D{D}.json')
            assert channel['certificate']['quantum_channel_preserved']
            fault=read(main/f'current_faults_{kind}_D{D}.json')
            assert fault['misdecoded']==fault['undetected_logicals']==fault['opposite_single_term_collisions']==0
            assert fault['finite_kept_gaps'] and fault['doublets']>0
            assert fault['actual_MWPM_type']=='Matching'
            canonical=next(r for r in structures if r['kind']==kind and r['D']==D and r['turn']==0)
            assert canonical['circuit_sha256']==channel['circuit_sha256']==fault['circuit_sha256']
            channels.append(channel);faults.append(fault)
    noisy=read(main/'current_multiplexing_p0.0001.json')
    ideal=read(main/'current_multiplexing_p0.json')
    assert sum(r['kept'] for r in ideal['rows'])==2048
    assert all(r['logical_errors']==0 for r in ideal['rows']+noisy['rows'])
    dem=read(continuity/'current_branch_dem_equivalence.json')
    assert all(r['max_probability_difference']<1e-12 for r in dem)
    boundary=read(continuity/'current_boundary_error_continuity.json')
    assert len(boundary)==6 and all(r['adaptive_matches_connected_circuit'] for r in boundary)
    comparator=read(diagnostic/'corner_comparison_diagnostic.json')
    assert comparator['same_with_exact_arithmetic_transform']
    negative=read(main/'simultaneous_three_two_fault_witness.json')
    assert negative['simultaneous_schedule_accepted']==False
    assert negative['detector_flips']==0 and negative['logical_flips']==128
    paths=[
        'code/src/cultiv/direct_graft_escape.py',
        'code/src/cultiv/fixed_boundary_escape.py',
        'code/src/cultiv/positioned_escape.py',
        'code/src/cultiv/_construction/_positioned_escape.py',
        'code/src/cultiv/_construction/_anchored_graft.py',
        'code/src/cultiv/_construction/_anchored_matchable.py',
        'code/src/cultiv/_construction/_direct_graft.py',
        'code/src/cultiv/_construction/_staged_three_boundary.py',
        'code/src/cultiv/_construction/_interior_three_boundary.py',
        'code/src/cultiv/_construction/_three_boundary_certificate.py',
        'code/src/cultiv/_construction/_escape_stage.py',
        'code/src/cultiv/_construction/_direct_graft_halo_recipes.json',
        'code/src/cultiv/_construction/_three_boundary_recipe.json',
        'code/src/cultiv/_decoding/_anchored_desaturation.py',
        'code/src/cultiv/_decoding/_desaturation_sampler.py',
        'code/src/gen/_chunk/_circuit_util.py',
        'tests/test_current_escape_audit.py',
        'tests/test_current_escape_continuity.py',
        'tests/test_current_corner_comparison.py',
        'tests/test_current_escape_audit_report.py',
    ]
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
    old=read(root/'code/docs/figures/escape_rgb_20261125/rgb_stabilizer_data.json')
    for p,h in old['source_sha256'].items():
        if p.startswith('code/src/') and p in hashes:assert hashes[p]==h
    total=sum(r['single_dem_terms'] for r in faults)
    surviving=sum(r['kept'] for r in faults)
    document=dict(
        status='current_default_finite_templates_pass_listed_functional_audits',
        scope=dict(dcolor=3,D=list(sizes),quarter_turns=list(range(4)),
            canonical_origins={'corner':[0,0],'edge':[6,6],'interior':[8,0]},
            defaults={'corner':'reference','edge':'halo','interior':'staged three-sided 3/3/2'},
            structural_cases=36,complete_channel_cases=9,single_dem_audit_cases=9,
            noise_model='uniform depolarizing p=0.0001',simulation='Clifford/Y proxy',
            arbitrary_coordinates_verified=False,dcolor5_direct_generalization_verified=False,
            exact_circuit_distance_D_verified=False,nondefault_rounds_verified=False,
            full_T_infidelity_verified=False,precision_error_rate_verified=False,
            loser_reset='existing ideal zero-duration convention'),
        scientific_circuit_files_changed_in_this_audit=False,
        total_single_dem_terms=total,postselection_surviving_single_dem_terms=surviving,
        surviving_single_term_misdecodes=0,undetected_single_term_logicals=0,
        structures=structures,channels=channels,faults=faults,
        multiplexing={'ideal':ideal,'noisy':noisy},branch_dem=dem,
        boundary_error_continuity=boundary,simultaneous_negative_control=negative,
        test_comparison_correction=dict(
            initial_run=str(main.relative_to(root)),
            initial_result='52 passed; 12 corner comparison assertions failed',
            intermediate_result='7 corner passed; 5 comparison assertions failed',
            cause='recompiled transformed chunks can renumber wires; fractional DETECTOR coordinates also differed in floating-point arithmetic',
            diagnostic=str(diagnostic.relative_to(root)),
            corrected_corner_run=str(corners.relative_to(root)),
            changed='test reference representation only; no science circuit or decoder change',
            original_tests_preserved=True),
        source_sha256=hashes)
    out=root/'code/docs'
    (out/'current_escape_audit_20261125.json').write_text(json.dumps(document,indent=2)+'\n')
    lines=[
        '2026-11-25 현재 코너·변·내부 Escape 재검증 보고',
        '',
        '판정',
        '  현재 기본값의 지정된 배치에서는 IC → 같은 위치의 Escape → ablation →',
        '  doublet 기반 PyMatching MWPM → complementary gap 실행과 아래 검증을 통과했다.',
        '  현재 회로에서 확인된 stabilizer 충돌·논리 채널 소실·미검출 단일 오류는 없다.',
        '  이는 아래의 유한한 설정에 대한 판정이며 모든 좌표·거리·오류 조합의 증명은 아니다.',
        '',
        '검증 대상',
        '  d1=3, 공통 패치 크기 D=15/19/23, 종류별 네 방향: 총 36배치.',
        '  회전 전 IC 원점: 코너 (0,0), 변 (6,6), 내부 (8,0).',
        '  코너: 현재 저장소의 Gidney 원본 생성 경로와 연산·기록까지 일치.',
        '  변: halo 기본 경로. 기존 두 국소 접합과 추가 물리 체크로 공통 영역에 직접 연결.',
        '  내부: 현재 three-sided 기본 경로. 첫 접합 3R → 세 번째 접합 3R → 최종 2R.',
        '  내부의 이전 halo 경로 및 잘못된 동시 세 면 개방은 현재 기본 구현의 증거로 사용하지 않았다.',
        '',
        '확인 항목',
        '  36/36: grown/final stabilizer 교환성, 논리 큐비트 수 1, 최종 기저별 degree<=2.',
        '  36/36: 근접 CNOT, 같은 TICK에서 CNOT 자원 중복 없음, IC 데이터 reset 없음.',
        '  36/36: IC–Escape 중간 MPP 없음, 회전 시 연산 순서 유지, 무잡음 각 256샷 이상 없음.',
        '  9/9: IC 경계부터 마지막 Escape 측정까지 전체 물리 회로의 X/Y/Z 논리 전달.',
        '       입력 stabilizer 제약 MPP는 검증 장치에만 넣었고 실제 실행 회로에 추가하지 않았다.',
        '       추가 데이터 초기화도 실제 Escape가 수행하며 검증 장치가 대신하지 않았다.',
        '       측정 기록과 부호에 따른 Pauli 프레임을 포함한 전달 관계를 검사했다.',
        '  내부: 세 접합면 교차, 세 번째 영역의 실제 연결 및 장식적인 Bell pair가 아님을 확인.',
        '  9/9: 실제 PyMatching MWPM 및 유한 complementary gap, 모든 단일 DEM 항 검사.',
        f'       총 {total:,}항, postselection 통과 {surviving:,}항의 오디코딩 0.',
        '       미검출 단일 논리 오류 및 동일 syndrome/반대 논리 결과 충돌도 0.',
        '       DEM 항은 여러 물리 오류 위치가 합쳐질 수 있으므로 위치 개수와 동일하지 않다.',
        '  D15 세 분기: 병렬 실행에서 승자에 투영한 DEM이 단독 회로 DEM과 정확히 일치.',
        '  D15 세 분기 각각 X/Z: IC 종료 경계의 실제 오류를 유지해 Escape으로 전달.',
        '  반례 검사: 채택하지 않은 동시 세 면 개방은 두 오류 반례를 재현했다.',
        '             현재 구현은 이 반례가 있는 동시 경로가 아니라 순차 3/3/2 경로다.',
        '',
        'D15 실제 multiplexing, p=1e-4, 총 2048샷 (seed=20261125)',
    ]
    for r in noisy['rows']:
        lines.append(f"  {r['kind']}: 선택 {r['selected']}, postselection 통과 {r['kept']}, 논리 오류 {r['logical_errors']}, doublet {r['doublets']}")
    lines.extend([
        '  기능 검사 표본이며 희귀 논리 오류율의 정밀 추정이 아니다.',
        '',
        '그림과 접합 구조에 대한 정정',
        '  변의 1큐비트 체크 20개와 내부의 불규칙한 빈 영역은 현재 구현에 실제로 있다.',
        '  체크가 다르게 배치됐다는 사실 자체는 stabilizer 충돌이나 논리 채널 소실의 증거가 아니다.',
        '  그림 모양만으로 접합 결함을 단정했던 설명은 철회한다.',
        '  반대로 디코딩 실행 성공만을 모든 배치·모든 성능의 검증 완료로 확대하지 않는다.',
        '',
        '미검증 범위',
        '  임의 IC 좌표, 새 변·내부 일반화의 d1=5, 비기본 라운드 설정, 모든 다중 오류 조합,',
        '  정확한 회로 거리 D, 실제 비-Clifford T 상태의 논리 오류율 및 큰 N 범위 성능 최적화.',
        '  crosstalk 제외 및 패자 reset 이상적·0시간이라는 기존 모델을 유지한다.',
        '  공통 target은 외곽 영역 기준이며 승자마다 국소 체크 구성은 다르다.',
        '',
        '검사 도구의 비교 오류와 재검증 기록',
        '  최초 통합 실행: 52 passed, 코너 대조 12 failed.',
        '  좌표를 바꾼 chunk를 재컴파일한 기준은 큐비트 번호가 달랐다.',
        '  표현을 맞춘 중간 실행: 코너 7 passed, 5 failed.',
        '  남은 차이는 DETECTOR 위치의 부동소수점 연산 순서였다. D15에서 단 하나의',
        '  DETECTOR 좌표 차이를 재현했고 측정 대상·회로 연산 차이가 아님을 확인했다.',
        '  최종 코너 대조는 동일한 좌표 변환 표현에서 전체 원본 회로와 정확히 비교했다.',
        '  과학 회로·디코더·잡음 모델은 변경하지 않았다. 초기 검사 소스와 실패 로그를 보존했다.',
        '',
        '원시 증거',
        '  '+str(main.relative_to(root)),
        '  '+str(corners.relative_to(root)),
        '  '+str(continuity.relative_to(root)),
        '  '+str(diagnostic.relative_to(root)),
        '  모든 사례별 결과·회로 SHA-256·소스 SHA-256은 동명 JSON에 포함.',
        '',
        '재현',
        '  ./collab.sh check pytest-outer-diagnostic --target tests/test_current_escape_audit.py',
        '  ./collab.sh check pytest --target tests/test_current_escape_continuity.py',
        '',
    ])
    (out/'current_escape_audit_20261125.txt').write_text('\n'.join(lines),encoding='utf-8')

