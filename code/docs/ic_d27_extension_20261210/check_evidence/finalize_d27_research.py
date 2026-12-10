from pathlib import Path
import json,hashlib,shutil,sys

root=Path('/root/document/MagicStateCultivation_CodexvsClaudeCode_v2')
wd=root/'.worktrees/collab-20261108-184202-b81d83/.worktrees/collab-20261108-224755-7bd1d3'
out=wd/'code/docs/ic_d27_extension_20261210'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
summary=read(out/'summary.json')
assert summary['completed'] and summary['all_shown_sites_IC_and_inplace_direct_Escape_verified']
a,b=summary['cases'];assert (a['d'],a['N'],b['d'],b['N'])==(3,48,5,20)
memo=wd/'code/docs/multiplexing_paper_notes_20261209.txt'
marker='D27 확장 실험 완료 — 2026-12-10'
if marker not in memo.read_text():
    text=f'''

{marker}
  d3 D27: 48/48곳, 코너4 + 변16 + 내부28. d5 D27: 20/20곳, 코너4 + 변8 + 내부8.
  두 배치 모두 기존 네코너, even-even 비반사 C4 orbit, 전체IC support Manhattan 간격>=2.
  d3 전체IC support15개, d5는42개. 전체 배치의 사용IC qubit은 각각720/840개.
  D27 공통 하드웨어1513개는 표준surface used_set + 원본d5 네코너 전체 회로 자원이다.
  과거 D15/19/23 nominal allocation에는 사용하지 않는 변 padding8개가 추가로 있었다.
  기존 대표6배치의 모든 실제 회전 회로는 표준surface+네코너 집합 안에 있음을 확인했다.
  D27에서는 이 padding을 새로 허용하지 않았고 모든 비코너의 회전된 전체 회로가 표준used_set 안이다.
  코너의 원래 허용된 돌출과 최종surface 데이터 경계를 구분한다.

탐색·배치의 의미:
  유한 기하 후보군은 d3 261orbit, d5 179orbit. 충돌 그래프의 cardinality 최대화 후
  변/내부 균형 및 orbit 사이 역제곱 근접 비용을 사용했다. 기하 최적은52/20개였다.
  d3 52개 제안은 IC100만회를 통과했으나 job1189(origin44,-4)의4회전에서
  현재 고정 출력 논리X와 국소Z 안정자가 반교환하여 현재 constructor가 실패했다.
  이4개만 제외한48개 배치를 별도로 만들고 IC100만회 및 전체승자 실험을 새로 수행했다.
  52개 IC 실험과48개 IC 실험을 합쳐48배치200만 샷으로 보고하지 않는다.
  제외된 위치의 보편적 불가능,48의 최대용량, 임의D 일반 정리를 주장하지 않는다.
  d5 20은 채택한 유한 기하군의 최적 구성을 모두 검증한 결과다. 무제약 전역최대는 아니다.
  D27에서는 이전 통과 후보에 국한하지 않고 seam 탐색도 확장했다. D23 대비24->48,
  16->20은 현재 확보한 대표 구성의 비교이며 patch 크기만 통제한 최대용량 비교가 아니다.

회로 구성과 검증:
  기존1/2보조 측정 family 유지. 비코너d3 변[3,2], 내부[3,3,2], d5[5,2] round.
  기존 초기화 선택 범위에서 full-D27 seam을 탐색하고 호환될 때 원래 reference product 패턴 복구.
  다른 위치의 성공 연결은 회로 설계의 template로만 사용한다. 실행 중 상태 이동이 아니다.
  d3 job493(origin22,-16)은 이번에 검증된 D27 job330(origin18,-12)의 연결로 완성했다.
  그 이전 template UNSAT는 그 template 제약군만의 배제이며 timeout은 미확정이다.
  새 post-data cat 측정, 작은L Escape후 성장, 새 하드웨어, IC끝 이상적 재준비 없음.
  grown k1; final static d3 k1 / 원본d5 k2. 교환성·전체입력syndrome·signed X/Y/Z 확인.
  독립 exact backward Pauli propagation에서 모든 canonical X/Y/Z의 부호까지 확인했다.
  각 canonical 물리회로에서 단일DEM오류의 수락오복호/미검출/반대논리충돌은 모두0.
  모든48/20 회전승자 분기의 실제ICprefix, winner-data 비초기화, 무잡음256회,
  연속 단독회로와 projected full DEM 일치, 교차IC오류항 부재를 검사했다.

정량 결과:
  최종 d3 48배치: IC100만회 중 적어도1곳 통과{a['IC_at_least_one_passed']},
      개별IC 평균통과율{a['individual_IC_acceptance']:.12f}.
      adaptive10000회 수락{a['accepted']}({a['accepted']/100:.2f}%), 수락논리오류{a['accepted_errors']}, 승자없음{a['no_passing_IC']}.
  최종 d5 20배치: IC100만회 중 적어도1곳 통과{b['IC_at_least_one_passed']},
      개별IC 평균통과율{b['individual_IC_acceptance']:.12f}.
      adaptive10000회 수락{b['accepted']}({b['accepted']/100:.2f}%), 수락논리오류{b['accepted_errors']}, 승자없음{b['no_passing_IC']}.
  p=1e-4, gap>=20, 실제IC통과자 중 균일선택, 기존 이상적 무시간 패자Reset.
  미검증승자0. 관측오류0은 실제오류율0 증명이 아니다. Clifford/Y proxy와 지정잡음모델.
  실제T 충실도, 전체회로거리D, 임의다중오류에 대한 인증은 별도다.

근거 경로:
  code/docs/ic_d27_extension_20261210/summary.json, METHOD_EN.txt, REPORT_EN.txt, sites.csv
  같은 폴더 ic_direct_escape_d3_d5_D27.png/pdf/svg: 동일축척, 모든표시위치 IC+직접Escape 초록.
  d3 최종: compatible/layouts/d3_D27.json 및 compatible/validation/d3_D27/
  d5 최종: layouts/d5_D27.json 및 validation/d5_D27/
  최초52개 제안은 proposals/d3_D27.json 및 validation/d3_D27/ic_million.json에 별도 보존.
  attempts/, reuse_first_templates/, check_evidence/에 실패·성공·소스·CLI로그·해시를 보존.
  연구 작업트리만 변경했다. 게시README와 기존증거는 보존했고 commit/push하지 않았다.
'''
    with memo.open('a') as f:f.write(text)
for p in [root/'AGENTS.md',wd/'AGENTS.md']:
    text=p.read_text()
    text=text.replace('현재 d3 대표 결과는 D15=12곳, D19=20곳, D23=24곳입니다.',
        '현재 d3 대표 결과는 D15=12곳, D19=20곳, D23=24곳, D27=48곳입니다.')
    text=text.replace('현재 d5 대표 검증 배치는 D15=5곳, D19=8곳, D23=16곳입니다.',
        '현재 d5 대표 검증 배치는 D15=5곳, D19=8곳, D23=16곳, D27=20곳입니다.')
    bullet='- D27(2026-12-10)은 d3 코너4/변16/내부28 및 d5 코너4/변8/내부8의 모든 IC·직접 Escape 승자 분기를 검증했습니다. d3 기하52개 제안 중 현재 고정논리와 충돌한4곳을 제외한48개이며, 최대용량 또는 제외위치의 불가능 증명이 아닙니다. 상세는 같은 연구 메모의 D27 절을 확인합니다.\n'
    if bullet not in text:text=text.replace('- 회전대칭·간격 등',bullet+'- 회전대칭·간격 등',1)
    p.write_text(text)

evidence=out/'check_evidence';evidence.mkdir(exist_ok=True)
shutil.copy2(__file__,evidence/'finalize_d27_research.py')
snapshot=evidence/'final_sources';snapshot.mkdir(exist_ok=True)
sources={}
paths=list((wd/'tests').glob('*d27*20261210.py'))+[
    wd/'tests/ic_d5_d23_free_initialization_sat_20261209.py',
    wd/'tests/ic_site_atlas_sat_20261126.py',wd/'tests/ic_site_atlas_cryptosat_20261126.py',
    wd/'tests/test_ic_d5_d23_recheck_20261209.py',wd/'tests/ic_d5_spaced_branches_20261209.py']
for p in paths:
    shutil.copy2(p,snapshot/p.name);sources[str(p.relative_to(wd))]=sha(p)
logs=[]
for cp in sorted((wd/'.collab/checks').glob('20261210-*/*/command.json')):
    if 'd27' not in cp.read_text():continue
    dest=evidence/'cli'/cp.parent.parent.name/cp.parent.name
    shutil.copytree(cp.parent,dest,dirs_exist_ok=True)
    logs.append(str(dest.relative_to(out)))
attempts=[]
for p in sorted((out/'attempts').glob('d*/*/result.json')):
    r=read(p);attempts.append(dict(path=str(p.relative_to(out)),sha256=sha(p),
        d=r['d'],job=r['job'],tag=r['tag'],completed=r.get('completed'),
        passed=r.get('passed'),status=r.get('status'),error=r.get('error'),
        first_search=r.get('construction',{}).get('first_search',{}).get('solver_message'),
        third_search=r.get('construction',{}).get('third_search',{}).get('solver_message')))
known_sources={sha(p) for p in evidence.rglob('*.py')}
assert all(read(out/r['path'])['source_sha256'] in known_sources for r in attempts)
(out/'exploration_summary.json').write_text(json.dumps(dict(attempts=attempts,
    interpretation='Template UNSAT, timeouts and constructor failures are not global no-go proofs.'),indent=2)+'\n')
artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
    if p.is_file() and p!=evidence/'manifest.json'}
(evidence/'manifest.json').write_text(json.dumps(dict(completed=True,source_sha256=sources,
    artifact_sha256=artifacts,cli_logs=logs,all_output_local=True,committed_or_pushed=False),indent=2)+'\n')
print(json.dumps(dict(final_sites=[a['N'],b['N']],accepted=[a['accepted'],b['accepted']],
    accepted_errors=[a['accepted_errors'],b['accepted_errors']],archived_checks=len(logs),artifacts=len(artifacts))))
