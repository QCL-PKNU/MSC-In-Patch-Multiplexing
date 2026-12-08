"""Evidence reconciliation only; this passing test never certifies new Escape sites."""
import csv
import hashlib
import json

from test_ic_direct_escape_completion_20261208 import ROOT, PREVIOUS, OUT, write


def test_completion_status():
    contract = json.loads((PREVIOUS / 'contract.json').read_text())
    old = json.loads((PREVIOUS / 'STATUS.json').read_text())
    sites_path = ROOT / 'code/docs/ic_escape_validation_map_20261208/sites.csv'
    with sites_path.open() as f:
        sites = list(csv.DictReader(f))
    assert len(sites) == 141
    assert sum(s['direct_Escape_verified'] == 'True' for s in sites) == 39
    assert all(s['IC_verified'] == 'True' for s in sites)
    for layout in contract['layouts'].values():
        p = ROOT / layout['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == layout['sha256']
    for job in contract['jobs'].values():
        p = ROOT / job['old_evidence']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == job['old_sha256']
    attempts = []
    for p in sorted(OUT.glob('physical*/**/audit.json')):
        row = json.loads(p.read_text())
        snapshot = row['source_snapshot']
        assert (PREVIOUS / 'sources' / snapshot / 'manifest.json').is_file()
        cp = p.parent / 'circuit.stim'
        if row.get('circuit_sha256'):
            assert hashlib.sha256(cp.read_bytes()).hexdigest() == row['circuit_sha256']
        assert 'error' in row or row.get('passed'), f'Unfinished audit: {p}'
        a = row.get('audit', {})
        attempts.append(dict(path=str(p.relative_to(ROOT)), case=row.get('case',p.parent.name),
            scheme=row.get('scheme','cat_v1'), stage=row['stage'], passed=row['passed'],
            ticks=row.get('ticks'), source_snapshot=snapshot,
            circuit_sha256=row.get('circuit_sha256'),
            signed_channel=a.get('complete_channel',{}).get('quantum_channel_preserved'),
            single_faults=a.get('single_faults')))
    assert not any(a['passed'] for a in attempts), 'Run all physical winner branches before revising adoption.'
    prepared = []
    for p in sorted(OUT.glob('*_preparation_repair_v2.json')):
        r = json.loads(p.read_text())
        assert r['preparation_screen_passed'] and not r['physical_accepted']
        last = r['attempts'][-1]
        assert last['screen']['undetected'] == last['screen']['collision_pairs'] == 0
        assert all(last['distances'][b]['exact'] for b in 'XZ')
        prepared.append(dict(case=r['case'],baseline=r['baseline'],screen=last['screen'],
            static_distances={b:last['distances'][b]['distance'] for b in 'XZ'},
            protection=last['protection']))
    by_case = {}
    for a in attempts:
        by_case.setdefault(a['case'], []).append(a['path'])
    ledger = []
    for s in sites:
        d,D,index = int(s['d']),int(s['D']),int(s['index'])
        matching = [key for key,j in contract['jobs'].items()
                    if j['input']['d']==d and j['input']['D']==D and index in j['selected_sites']]
        assert len(matching) == 1
        key = matching[0]
        ledger.append(dict(d=d,D=D,site=int(s['site']),index=index,canonical_job=key,
            IC_verified=True,direct_Escape_verified=s['direct_Escape_verified']=='True',
            canonical_representative_attempts=by_case.get(key,[]),
            actual_site_newly_verified=False,newly_adopted=False))
    write('site_status.json', ledger)
    counterexample_path = OUT/'d5_D15_j0119_flagged_remaining_faults.json'
    counterexample = json.loads(counterexample_path.read_text())
    assert counterexample['collision_pairs'] == 3
    assert counterexample['hard_kept_collision_pairs'] == 2
    cost = json.loads((OUT/'post_data_verification_cost_proposal.json').read_text())
    assert not cost['implemented'] and not cost['scientific_accepted']
    status = dict(scientific_task_complete=False, all_positions_verified=False,
        IC_verified_sites=141, retained_direct_sites=39, missing_validated_direct_sites=102,
        new_circuits_adopted=0, cases=old['cases'], preparation_diagnostics=prepared,
        physical_candidate_attempts=attempts, new_parallel_branches_verified=False,
        d5_interior_flagged_counterexample=dict(path=str(counterexample_path.relative_to(ROOT)),
            collision_pairs=3, hard_kept_collision_pairs=2, pairs=counterexample['pairs']),
        canonical_jobs_attempted=len(by_case),
        research_scope='Three canonical representatives only; no new rotated-site or parallel-branch acceptance',
        preserved_evidence_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (PREVIOUS/'contract.json',PREVIOUS/'STATUS.json',sites_path)},
        new_million_shots=False, required_audits=contract['required_audits'],
        next_design_proposal=dict(name='post_data_cat_verification', implemented=False,
            user_decision_required=True,
            reason='AGENTS.md: important physical design changes require concrete evidence and user judgment',
            sequence=['prepare cat','verify cat','couple cat to data',
                      'verify cat again (proposed addition)','measure cat'],
            constraints='Same IC position, fixed full-D domain, allocation, noise and acceptance criteria',
            cost_analysis=cost,
            limitation='May expose cat faults after coupling; does not guarantee detection of dirty-bridge data faults'),
        note='Diagnostic tests and static distance certificates do not imply physical Escape acceptance.')
    write('STATUS.json',status)
    lines = ['IC → 직접 Escape 추가 작업 결과 (2026-12-08)', '',
        '미완료: IC 141/141, 기존 직접 Escape 39/141, 남은 위치 102개. 새 채택 0개.',
        'd3/d5 × D=15/19/23의 모든 동결된 위치가 최종 검증 대상이다.',
        '일부 위치의 작은 L Escape 후 확장 또는 상태 이동 증거는 직접 Escape 완료로 세지 않는다.',
        '', '이번에 해결한 부분',
        '- 대표 세 위치의 외부 준비 오류를 분석해, 같은 신호와 반대 논리 결과를 만드는 준비 오류 쌍을 분리했다.',
        '- 준비 오류만 주입한 이상 측정 진단에서 세 위치 모두 미검출 0, 충돌 0이다.',
        '- 보호 자원이 외부 데이터를 고립시키지 않도록 배치 조건을 보완했다.',
        '- d5 내부/변 두 위치에서 기존 cat 측정의 실제 인접 경로 배치가 가능해졌다.',
        '- 위 결과는 전체 물리 회로의 검증 통과가 아니다.',
        '- 이번 실제 회로 시험 범위는 대표 3개 위치이다. 회전된 모든 위치를 새로 실행했다는 뜻이 아니다.',
        '', '실제 물리 회로 결과',
        '후보 | 위치 | TICK | 미검출 | 충돌 | 오보정']
    for a in attempts:
        f = a['single_faults']
        if f:
            lines.append(f"{a['scheme']} | {a['case']} | {a['ticks']} | {f['undetected']} | {f['opposite_observable_collisions']} | {f['misdecoded']}")
        else:
            lines.append(f"{a['scheme']} | {a['case']} | 회로 구성 중 실패: {a['stage']}")
    lines += ['',
        '모든 DEM 단일 오류의 미검출·충돌·오보정이 각각 0이어야 한다는 기존 기준을 유지했다.',
        '수치는 단일 오류 항의 개수이며 몬테카를로 실패 횟수나 최종 논리 오류 확률이 아니다.',
        '이번 후보들의 채택 실패는 해당 위치에서 직접 Escape가 불가능하다는 증명이 아니다.',
        '', '구체적 반례: d5 D15 내부 flag 후보',
        '충돌 3개 중 2개가 기존 hard postselection 이후에도 남는다.',
        '예: 동일한 D623 검출 신호에 논리 L0가 없는 단일 오류와 있는 단일 오류가 모두 존재한다.',
        '동일 입력에 서로 다른 정답이 요구되므로 디코더 설정 변경만으로 둘 다 올바르게 고칠 수 없다.',
        '실제 게이트와 큐비트 좌표는 d5_D15_j0119_flagged_remaining_faults.json에 보존했다.',
        '', '다음 설계 제안 — 사용자 판단 대기',
        '현재: cat 준비 → 사전 검증 → 데이터 결합 → cat 측정',
        '제안: cat 준비 → 사전 검증 → 데이터 결합 → 사후 검증 추가 → cat 측정',
        'IC 위치, 하드웨어, 직접 Escape 조건, 오류 모델과 수용 기준을 유지한다.',
        '추가 게이트·측정·시간 비용과 그 잡음을 모두 실제 회로에 포함해야 한다.',
        '기존 검증 경로 1회를 추가하는 비용 계산: 대표 세 후보의 TICK 약 32~34% 증가.',
        'd3 변: 69,730 → 93,275; d5 내부: 295,071 → 393,917; d5 변: 328,836 → 433,058.',
        '이는 경로를 그대로 쓸 때의 게이트 수 계산이며 새 회로의 실행/검증 결과가 아니다.',
        '이 변경이 오류를 모두 해결한다고 확인된 것은 아니다. 별도 실제 회로 감사가 필요하다.',
        'AGENTS.md의 중요한 물리 설계 변경 사용자 판단 지시에 따라 아직 구현/실행하지 않았다.',
        '', '후속 완료 조건',
        '1. 대표 후보의 실제 단일 오류 기준 통과.',
        '2. 남은 모든 위치 및 회전, 실제 병렬 IC의 모든 승자 분기와 loser reset 연결 검증.',
        '3. 요구된 잡음 표본 실험을 완료하고 그 근거로 위치별 그림과 완료 수를 갱신.',
        '', '증거: STATUS.json, site_status.json, physical*/ 각 audit.json 및 circuit.stim.',
        '이 상태 집계 테스트의 통과는 증거 보존과 정직한 집계를 뜻하며 새 Escape 통과가 아니다.', '']
    (OUT/'REPORT_KO.txt').write_text('\n'.join(lines))
