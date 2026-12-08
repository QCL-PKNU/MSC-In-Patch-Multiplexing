"""Assemble source-traceable experimental verdicts, without promoting a candidate."""
import hashlib
import json
import os
from pathlib import Path


def test_assemble_simultaneous_experiment_report():
    root=Path(__file__).resolve().parents[1]
    def directory(run,kind='pytest-outer-diagnostic'):
        return root/'.collab/checks'/run/kind
    audit=directory('20261125-210857-583878')
    read=lambda p:json.loads(p.read_text())
    structures=[read(p) for p in sorted(audit.glob('simultaneous_structure*.json'))]
    faults=[read(p) for p in sorted(audit.glob('simultaneous_faults*.json'))]
    assert len(structures)==12 and len(faults)==3
    assert all(r['functional_checks_passed'] and r['full_xyz_channel']['quantum_channel_preserved'] for r in structures)
    assert all(r['all_three_interfaces_in_first_growth'] for r in structures)
    assert all(r['misdecoded']==r['undetected_single_logicals']==0 for r in faults)
    assert all(r['opposite_single_syndrome_collisions'] and not r['fault_protection_gate_passed'] for r in faults)
    for row in faults:
        matching=next(r for r in structures if r['D']==row['D'] and r['turn']==0)
        assert matching['circuit_sha256']==row['circuit_sha256']
    witness=read(audit/'simultaneous_three_two_fault_witness.json')
    assert witness['detector_flips']==0 and witness['logical_flips']==witness['shots']==128
    preserved=read(audit/'simultaneous_default_preserved.json')
    assert preserved['all_previous_source_hashes_unchanged'] and preserved['staged_default_circuit_unchanged']
    inventory=read(directory('20261125-210942-162533','pytest')/'simultaneous_detector_inventory.json')
    assert next(r for r in inventory if r['kind']=='simultaneous')['unrepresented_constraint_count']==0
    searches={
        'x_orders_and_fixed_first':read(directory('20261125-205902-328126')/'simultaneous_order_search.json'),
        # The latter 16 cases in this initial file had a missing-TICK bug in
        # some schedules. Only its first 27 cases are used; all block cases
        # below were rerun after fixing that EXPERIMENTAL schedule bug.
        'z_orders_and_seam_sort':read(directory('20261125-210101-378826')/'simultaneous_schedule_search.json')[:27],
        'block_positions_corrected':read(directory('20261125-210537-368752')/'simultaneous_schedule_search.json'),
        'bell_preparation_corrected_connector':read(directory('20261125-210519-609284')/'simultaneous_bell_search.json'),
    }
    assert [len(v) for v in searches.values()]==[48,27,16,4]
    assert all(not r.get('exception') and not r['scientific_gate_passed']
               for rows in searches.values() for r in rows)
    assert searches['x_orders_and_fixed_first'][0]['circuit_sha256']==next(
        r['circuit_sha256'] for r in faults if r['D']==15)
    gap_path=max(root.glob('.collab/checks/*/pytest/simultaneous_gap_followup.json'),
                 key=lambda p:p.stat().st_mtime)
    gap_rows=read(gap_path)
    assert len(gap_rows)==3
    for row in gap_rows:
        previous=next(r for r in faults if r['D']==row['D'])
        assert row['errors']==previous['stochastic_logical_errors']
    sources=[
        'code/src/cultiv/_construction/_simultaneous_three_boundary.py',
        'code/src/cultiv/_construction/_simultaneous_resource_connection.py',
        'tests/test_simultaneous_three_boundary_exploration.py',
        'tests/test_simultaneous_three_boundary_schedule_search.py',
        'tests/test_simultaneous_three_boundary_bell_exploration.py',
        'tests/test_simultaneous_three_boundary_audit.py',
        'tests/test_simultaneous_detector_inventory.py',
        'tests/test_simultaneous_gap_followup.py',
        'tests/test_simultaneous_three_boundary_report.py',
    ]
    result=dict(status='functional_simultaneous_graft_verified; strict_fault_gate_not_passed',
        promoted_to_default=False,scope=dict(dcolor=3,Ds=[15,19,23],rotations=[0,1,2,3],
            graft_rounds=3,matchable_rounds=2,simultaneous_means='all three interfaces in the first graft cycle, not all CNOT gates at one instant'),
        principles_source='https://arxiv.org/html/2409.17595v1#S2.SS4',
        structures=structures,faults=faults,multiplexing=read(audit/'simultaneous_multiplexing.json'),
        two_fault_witness=witness,previous_implementation_preserved=preserved,
        measurement_constraint_inventory=inventory,
        stochastic_gap_followup=gap_rows,stochastic_gap_raw_path=str(gap_path.relative_to(root)),
        searches=searches,configurations_tested=95,configurations_are_not_claimed_unique_circuits=True,
        search_scope='frozen three-interface layout with local schedule/resource-preparation variations, not all possible grafts',
        initial_experimental_harness_corrections=[
            'Inserted missing TICK between fixed-block measurements and the following seam resets; reran all 16 block cases.',
            'Resource prefix connector now verifies the actual initial color-code X/Y/Z channel; it no longer demands that the larger grown-code input stabilizers pre-exist before resource preparation. All 4 Bell cases rerun.',
        ],
        raw_audit=str(audit.relative_to(root)),
        source_sha256={s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in sources})
    docs=root/'code/docs'
    (docs/'simultaneous_three_interface_experiment_20261125.json').write_text(json.dumps(result,indent=2)+'\n')
    terms=sum(r['single_dem_terms'] for r in faults);kept=sum(r['surviving'] for r in faults)
    fault_lines='\n'.join(f"  D{r['D']}: 단일 DEM {r['single_dem_terms']:,}항 / postselection 통과 {r['surviving']:,}항 / 오디코딩 {r['misdecoded']} / 반대 논리 동일-syndrome 쌍 {len(r['opposite_single_syndrome_collisions'])}" for r in faults)
    mux=result['multiplexing']
    mux_lines='\n'.join(f"  {r['kind']}: 선택 {r['selected']}, 최종 통과 {r['kept']}, 논리 오류 {r['errors']}" for r in mux['rows'])
    gap_lines='\n'.join(f"  D{r['D']}: 4096샷 중 통과 {r['kept']}, 오류 {r['errors']}, 오류 샷 gap={r['error_gaps']}; gap>=20 통과 {r['thresholds'][2]['kept']}, 오류 {r['thresholds'][2]['errors']}" for r in gap_rows)
    text=f'''2026-11-25 내부 IC의 세 면 동시 접합: 별도 실험 결과

판정
  세 면을 첫 graft 라운드부터 연결하는 실제 회로를 구성하고,
  stabilizer 구조, 전체 Escape의 X/Y/Z 논리 전달, doublet MWPM 및 gap 계산을 확인했다.
  그러나 두 오류가 검출되지 않고 논리 결과를 뒤집는 사례가 남아 있으므로,
  기존 단계적 구현과 동일한 오류 보호 검사를 통과한 대체 회로로 채택하지 않았다.
  기존 단계적 기본 회로와 이전 검증 대상 소스는 해시까지 동일하다.

무엇을 구성했는가
  실제 IC를 내부 원래 위치에 유지하고 같은 surface-code 기준 영역으로 직접 접합한다.
  초기 두 면만 안정화하는 구간 없이, 첫 측정 라운드부터 세 번째 green-Z 6체 체크를
  포함한 전체 세 면의 graft stabilizer를 측정한다. 3R 안정화 뒤 keep/drop/split
  ablation을 적용하고 matchable code에서 2R 측정한다. 최종 MPP는 출력 검사용이다.
  동시는 같은 최초 graft 라운드에서 모두 시작한다는 뜻이다. 모든 CNOT을 같은
  시각에 실행한다는 뜻이 아니며, 근접 CNOT 순서와 공유 큐비트 제약은 지킨다.

Gidney 원리와 이 실험의 확장 부분
  원문 2.4절은 두 경계를 붙이는 코너 grafting, superdense 측정, 안정화 후
  stabilizer 유지·제거·분할을 설명한다. 2.5절의 가상 doublet과 MWPM/gap은
  원래 디코더를 그대로 사용하며, 기존 observable-frame 어댑터도 바꾸지 않았다.
  내부 세 번째 면의 green-Z 확장, 외부 체크 및 측정 순서는 이 저장소의 확장 설계다.
  원본 코너 회로를 세 번 복사하거나 원문이 내부 세 면을 이미 증명했다는 뜻은 아니다.
  출처: https://arxiv.org/html/2409.17595v1#S2.SS4

기능 검증
  d1=3, D=15/19/23, 네 회전의 12배치.
  모두 grown/final stabilizer 교환성, 논리 큐비트 수 1, 최종 기저별 degree<=2를 통과.
  IC 데이터 reset/이동 없음, 중간 MPP 없음, 근접 CNOT 및 TICK 내 중복 없음.
  실제 첫 growth round에서 세 번째 확장 stabilizer를 측정함을 flow로 확인.
  각 크기의 전체 Escape 물리 회로에서 X/Y/Z signed 전달 관계를 확인했고,
  회전은 같은 연산을 좌표 변환한다. 무잡음은 배치별 256샷 모두 이상 없음.

MWPM과 남아 있는 오류 보호 한계
{fault_lines}
  합계 {terms:,}항 중 통과 {kept:,}항에서 오디코딩 0, 미검출 단일 논리 오류 0.
  각 회로에 실제 PyMatching과 가상 doublet을 사용하고 통과 샷의 유한 gap을 확인.
  그러나 동일한 syndrome에 반대 논리 결과를 주는 단일 오류 두 개가 존재한다.
  각각은 postselection으로 탈락하지만 둘이 함께 생기면 검출 신호가 상쇄된다.
  실제 두 오류를 강제 주입한 128샷에서 detector flip 0, logical flip 128을 재현했다.
  이는 자연 발생 오류율 100%라는 뜻이 아니라 특정 결함 조합의 재현 실험이다.
  D15 동시 회로의 독립 detector/observable 기록 rank와 결정된 측정 수가 모두
  1256으로 일치했다. 해당 후보의 기록 관계 누락으로 이 반례를 설명할 수 없다.
  비교 진단의 단계적 회로에는 기록 rank에 포함되지 않은 결정 관계 3개가 있다.
  그 활용 가능성은 이번 변경 대상이 아니며 기존 검증 결과를 무효화한다는 뜻은 아니다.

추가 탐색
  X 순서 및 fixed-first 여부 48설정, Z 순서/체크 정렬 27설정,
  fixed 블록 위치 16설정, 실제 근접 CNOT Bell 준비 4설정: 총 95설정.
  중복 회로가 포함되므로 95개의 서로 다른 회로라는 뜻은 아니다.
  최종 유효 실행에서 모두 입력 채널은 보존했으나 두 오류 검사를 통과한 후보는 없었다.
  실험 도구의 초기 TICK 누락과 자원 준비 입력-flow 가정은 별도 코드에서 수정하고
  영향받은 설정을 재실행했다. 이전 실패 로그도 보존했다.
  이는 고정된 체크 배치와 이 순서/초기화 후보군의 결과다.
  모든 동시 접합 설계의 불가능성 또는 단계적 방식의 필수성을 증명하지 않는다.

실제 multiplexing 연결 검사
  테스트에서만 내부 분기를 동시 후보로 바꾸고 기존 선택/상태/기록/디코더 실행기를 사용.
  D15, p=1e-4, 2048샷, seed=20261125:
{mux_lines}
  각 선택 분기의 DEM은 단독 회로 DEM과 일치했다.
  별도의 단독 잡음 샘플 결과(p=1e-4, seed=20261125)는 다음과 같다.
{gap_lines}
  여기의 오류는 실행 불가나 무잡음 채널 소실을 뜻하지 않는다. 단일 오류 전수검사를
  통과해도 다중 오류에 의한 논리 실패가 남을 수 있음을 보여 준다.
  희귀 오류율이나 비용 우월성의
  근거로 사용하지 않는다. 임의 좌표, d1=5, 정확한 거리 D는 검증 범위가 아니다.

파일 및 재현
  code/src/cultiv/_construction/_simultaneous_three_boundary.py
    simultaneous_example(dsurface=15, quarter_turns=0)
    make_simultaneous_three_boundary_escape(...)
  동시 실험 API이며 기본 단계적 API는 그대로다.
  ./collab.sh check pytest-outer-diagnostic --target tests/test_simultaneous_three_boundary_audit.py --target tests/test_three_boundary_staging_counterexample.py
  모든 원시 사례와 소스 해시는 동명 JSON에 기록했다.
  종합 검사: {audit.relative_to(root)}
'''
    (docs/'simultaneous_three_interface_experiment_20261125.txt').write_text(text)
    out=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/'simultaneous_report_validation.json').write_text(json.dumps(dict(
        report_written=True,source_hashes=result['source_sha256'],
        functional_cases=12,fault_gate_passed=False,default_preserved=True),indent=2)+'\n')
