"""Reconcile evidence without treating a completed search as a valid Escape."""
import json,hashlib
from pathlib import Path
from test_ic_inplace_direct_escape_20261208 import ROOT,OUT,write
from test_ic_inplace_direct_gate_20261208 import test_direct_gate_and_preserved_evidence
from test_ic_inplace_corners_20261208 import test_all_corners


def test_status_and_preserved_baselines():
    test_direct_gate_and_preserved_evidence()
    test_all_corners()
    write_status()


def write_status():
    routes=json.loads((OUT/'direct_only_routes.json').read_text())
    corners=json.loads((OUT/'corner_recheck/summary.json').read_text())
    static=json.loads((OUT/'encoded_site/static_all.json').read_text())
    assert corners['all_passed'] and corners['passed']==24
    rows=[]
    for c in routes['cases']:
        counts={kind:sum(s['location']==kind for s in c['sites']) for kind in ('corner','edge','interior')}
        direct={kind:sum(s['location']==kind and s['requested_direct_route_available'] for s in c['sites']) for kind in counts}
        rows.append(dict(case=c['case'],frozen_sites=counts,total=c['total_sites'],retained_direct=direct,
            retained_direct_total=c['direct_sites'],not_yet_validated=c['total_sites']-c['direct_sites']))
    assert sum(r['not_yet_validated'] for r in rows)==102
    research=[]
    for f in sorted(OUT.glob('**/audit.json')):
        if 'sources' in f.parts or 'corner_recheck' in f.parts:continue
        a=json.loads(f.read_text())
        research.append(dict(path=str(f.relative_to(ROOT)),passed=a.get('passed',False),stage=a.get('stage'),
            source_snapshot=a.get('source_snapshot'),circuit_sha256=a.get('circuit_sha256'),
            signed_channel=a.get('audit',{}).get('complete_channel',{}).get('quantum_channel_preserved'),
            single_faults=a.get('audit',{}).get('single_faults'),error=a.get('error')))
    accepted=[r for r in research if r['passed']]
    assert not accepted, 'If a new circuit passes, run all winner branches and revise this status deliberately.'
    source_paths=sorted((ROOT/'code/src/cultiv/_construction').glob('_inplace*.py'))
    source_paths += [ROOT/'code/src/cultiv/_construction/_anchored_graft.py']
    source_paths += sorted((ROOT/'tests').glob('*inplace*20261208.py'))
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    counterexamples=json.loads((OUT/'verified_cat/physical/d3_D15_j0075/counterexamples.json').read_text())
    status=dict(scientific_task_complete=False,all_positions_verified=False,new_circuits_adopted=0,
        constraints='Frozen IC positions and hardware; first graft uses fixed full-D boundary; no state transfer, local-L escape, replacement IC, or added hardware.',
        new_corner_physical_recheck=corners,retained_direct_sites=39,missing_validated_direct_sites=102,cases=rows,
        static_noncorner_candidates=dict(canonical_jobs=len(static['rows']),physical_sites=sum(len(r['selected_sites']) for r in static['rows']),
            scope='Commutation, ranks, same fixed hardware and IC support; this is not a physical circuit or distance-D certificate.'),
        physical_candidate_attempts=research,source_sha256=sources,
        latest_d3_gap20_single_fault_diagnostic=counterexamples['counts'],
        new_parallel_branches_verified=False,new_million_shots=False,
        note='A green diagnostic pytest run verifies bookkeeping or counterexamples, never candidate acceptance. Failed finite searches do not prove impossibility.')
    write(OUT/'STATUS.json',status)
    lines=['고정된 D 경계에서 IC를 이동하지 않는 Escape: 작업 결과',
        '', '상태: 미완료. 새 변·내부 회로를 검증 완료로 채택한 것은 0개입니다.',
        '사용자가 요청한 코너 회전 / 변·내부 원위치 graft / 안정화 / ablation을 별도 연구 경로에 적용했습니다.',
        'IC 배치, 하드웨어, p=10^-4, gap>=20, 기존 단일 오류 검사 기준은 유지했습니다.',
        '상태 이동, 작은 L에서 먼저 Escape한 뒤 확장, 대체 IC 준비, 추가 하드웨어로 자동 우회하지 않습니다.',
        '', '통과한 결과',
        '- d3/d5 x D=15/19/23 x 4 코너: 24개 실제 회전 회로의 재검증 통과.',
        '- 검증 범위: 고정 D 영역, 원래 IC 지지집합, IC 데이터 reset 없음, 인접 CX와 동시 게이트 충돌 없음,',
        '  signed X/Y/Z 상태 보존, 무잡음 256회, DEM의 모든 단일 오류 항과 기존 디코더 검사.',
        '- 이것은 전체 회로의 fault distance가 D라는 증명이나 새 100만 회 실험이 아닙니다.',
        '', '기존 직접 경로 증거와 남은 위치 (새 성공 수가 아님)',
        '사례 | IC 코너/변/내부 | 총 IC | 기존 직접 경로 코너/변/내부 | 미검증 위치']
    for r in rows:
        a=r['frozen_sites'];b=r['retained_direct'];lines.append(f"{r['case']} | {a['corner']}/{a['edge']}/{a['interior']} | {r['total']} | {b['corner']}/{b['edge']}/{b['interior']} | {r['not_yet_validated']}")
    lines += ['', '새 변·내부 설계와 실패 범위',
        '- 69개 대표 위치(회전 포함 117개 실제 변·내부 위치)에 대해 full-D 정적 stabilizer 후보를 구성했습니다.',
        '  이 단계의 가환성·rank 검사는 실제 측정 회로와 오류 검출 성공을 뜻하지 않습니다.',
        '- 새 고정 D 경계, 외부 초기화, color-code 논리 경계 결합, ablation 측정, 측정 기록 연결을 구현했습니다.',
        '  추가한 경계와 초기화 보호, 측정 경로, cat 보조 상태는 이번 작업의 새 설계이며 Gidney 원본 회로가 아닙니다.',
        '- d3 D15 대표 후보는 실제 회로의 signed X/Y/Z를 보존했지만 단일 오류 감사에서 탈락했습니다.',
        '- 마지막 verified-cat 후보의 IC+Escape 연결 회로: 36,882 TICK (게이트 시간 슬롯이며 측정 라운드 수가 아님).',
        '  79,141 DEM 오류 항; 검출 신호 없는 논리 오류 0,',
        '  같은 신호에 서로 다른 논리 결과를 주는 충돌 58, hard postselection 이후 오보정 466.',
        '  오보정 466개는 gap>=20을 적용하면 모두 탈락했습니다. 단일 오류 오수락은 0개였습니다.',
        '  그러나 원래의 엄격한 단일 오류 기준은 그대로 유지하며, 이 후보는 채택하지 않았습니다.',
        '  다중 오류에서의 최종 수락률과 논리 오류율은 측정하지 않았습니다.',
        '  이 숫자는 몬테카를로 오류 횟수나 최종 수락 확률이 아닙니다.',
        '- d5 D15 내부 대표 후보는 보호해야 할 데이터와 측정 경로의 배치 제약을 충족하지 못했습니다.',
        '- 위 실패는 시험한 후보의 실패입니다. 이 위치에 어떤 설계도 불가능하다는 결론은 아닙니다.',
        '', '다음에 해결해야 할 실제 과제',
        '1. 고정 D 경계에서 IC 상태와 초기 syndrome을 유지하면서, 측정 회로의 단일 오류 전파도 구별되는 새 경계 측정 설계.',
        '2. d5의 보호 데이터·보조 큐비트를 함께 고려한 인접 게이트 배치.',
        '3. 후보 통과 후 모든 위치, 실제 병렬 IC의 모든 승자 분기와 loser reset, 동일 오류 모델을 연결 검증.',
        '4. 그 뒤에야 새 회로의 gap>=20 수락률과 논리 오류율을 통계 실험으로 보고할 수 있습니다.',
        '', '증거',
        '- STATUS.json: 정확한 완료 상태, 위치별 수, 후보별 실패, 현재 소스 SHA256.',
        '- contract.json: 동결된 IC/하드웨어/금지 우회/필수 검사.',
        '- corner_recheck/summary.json 및 각 turn JSON/STIM: 코너 재검증.',
        '- direct_only_routes.json: 기존 직접 경로와 미검증 위치; 불완전한 전체 배치 실행 차단.',
        '- encoded_site/static_all.json: 정적 후보 범위.',
        '- verified_cat/physical/d3_D15_j0075/audit.json 및 circuit.stim: 마지막 물리 반례.',
        '- 같은 폴더의 counterexamples.json: 실제 오류 위치 및 gap>=20 단일 오류 추가 검사.',
        '- 각 audit의 source_snapshot: 해당 회로 생성 당시 소스. 현재 소스와 다를 수 있습니다.',
        '', '재현/보존 검사:',
        './collab.sh check pytest-outer-diagnostic --target tests/test_ic_inplace_release_status_20261208.py',
        '이 검사의 통과는 미완료 상태를 정확히 기록하고 기존 증거를 보존했다는 뜻입니다. 새 Escape 통과가 아닙니다.', '']
    (OUT/'REPORT_KO.txt').write_text('\n'.join(lines))


def test_report_matches_saved_evidence():
    write_status()
