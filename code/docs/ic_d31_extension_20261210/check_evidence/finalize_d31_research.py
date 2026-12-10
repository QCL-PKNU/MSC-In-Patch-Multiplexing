from pathlib import Path
import json, hashlib, shutil
from collections import Counter
root=Path('/root/document/MagicStateCultivation_CodexvsClaudeCode_v2')
wd=root/'.worktrees/collab-20261108-184202-b81d83/.worktrees/collab-20261108-224755-7bd1d3'
out=wd/'code/docs/ic_d31_extension_20261210'
combined=wd/'code/docs/ic_verified_ten_panel_20261210'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for path in (out/'attempts').glob('d*/*/result.json'):
    assert read(path).get('completed'), f'Exploratory process still active: {path}'
s=read(combined/'summary.json')
assert s['completed'] and s['all_shown_sites_IC_and_inplace_direct_Escape_verified']
for name,digest in s['source_sha256'].items():
    path=(wd/name).resolve(strict=True);path.relative_to(wd)
    assert sha(path)==digest, f'Stale figure source: {name}'
for pattern in ('reuse_seam_templates/*.json','hybrid_templates/*.json','preparation_guidance_specs/*.json',
        'attempts/d*/*/preparation_guidance.json','filtered_geometry/d5_D31/filter.json',
        'filtered_geometry/summary.json','d5_job1169_logical_role_diagnostic.json','d5_replacement_geometry.json'):
    for record in out.glob(pattern):
        manifest=read(record).get('source_sha256',{})
        assert isinstance(manifest,dict)
        for name,digest in manifest.items():
            path=(wd/name).resolve(strict=True);path.relative_to(wd)
            assert sha(path)==digest, f'Stale exploration source: {name}'
cases=[c for c in s['cases'] if c['D']==31]
assert len(cases)==2 and [c['d'] for c in cases]==[3,5]
for c in cases:
    assert c['N']==c['verified']
    lp=wd/c['layout_path'];vp=lp.parent.parent/f"validation/d{c['d']}_D31"
    b=read(vp/'branch_validation.json')
    assert b['layout_sha256']==sha(lp)
    assert b['completed'] and b['unresolved_branches']==b['trials_with_unresolved_winner']==0
    assert b['validated_branches']==c['N']
(out/'summary.json').write_text(json.dumps(dict(completed=True,cases=cases,
    all_shown_sites_IC_and_inplace_direct_Escape_verified=True,
    combined_summary=str((combined/'summary.json').relative_to(wd)),
    combined_summary_sha256=sha(combined/'summary.json'),
    unrestricted_capacity_claimed=False,common_search_coverage_across_sizes_claimed=False),indent=2)+'\n')
report=['D31 IC and same-state in-place direct Escape: completed results (2026-12-10)','',
    'd D N corner edge interior accepted/10000 accepted_errors IC_at_least_one/1000000']
for c in cases:
    k=c['counts'];report.append(f"{c['d']} 31 {c['N']} {k['corner']} {k['edge']} {k['interior']} {c['accepted']} {c['accepted_errors']} {c['IC_at_least_one_passed']}")
report+=['','Geometry proposals: d3 72 sites in361 eligible C4 orbits; d5 28 sites in267 eligible C4 orbits.',
    'Finite-family geometric cardinality optima were proved. These are not unrestricted capacity bounds.',
    'For d5, original job1169 put fixed logical data at an original local flag ancilla (45,15).',
    'That circuit was not accepted. No single-orbit replacement preserved the other six orbits and support gap.',
    'Filtering both grown and ablated local roles/stabilizer compatibility removed16 of267 candidate orbits.',
    'The same MILP objectives then selected28 sites from251 eligible orbits; fresh IC evidence was generated.',
    'This is a design-time candidate reselection, not transport of an already cultivated state.',
    'Original and filtered proposals, rejected attempts and both IC runs remain separately archived.',
    'See filtered_geometry/, d5_job1169_logical_role_diagnostic.json and d5_replacement_geometry.json.',
    'Final counts above require completed physical and full-parallel winner evidence, not just geometry or SAT status.',
    'Every final layout: noisy IC1000000 and adaptive10000, p=1e-4, decoder gap>=20.',
    'Every canonical circuit: original physical measurement family, full signed XYZ channel, noiseless256,',
    'zero accepted single-DEM-fault misdecoding, undetected faults and opposite-observable collisions.',
    'Exact signed XYZ was independently checked by backward Pauli propagation.',
    'Every rotated winner: actual frozen parallel IC prefix, no winner-data reset, noiseless256,',
    'projected full DEM equal to the continuous single-site DEM, no cross-IC fault terms.',
    'Noncorner full circuits remain in standard D31 surface used_set; original corner protrusions are retained.',
    'Common D31 hardware:1977 sites. Full IC support:15 sites for d3,42 for d5; support Manhattan separation>=2.',
    'Grown k1, final static d3k1 and original d5k2. No extra post-data cat measurement, transport,',
    'small-L Escape followed by growth, or ideal IC repreparation. Existing ideal zero-duration loser resets.',
    'Optional seam templates guide search only; full-D31 constraints and all physical acceptance gates are retained.',
    'The actual SAT backend is NativeXorSolver/CryptoMiniSat with cardnetwrk constraints; inherited info engine labels are not the backend identity.',
    'A SAT intermediate assignment can still need dependency cuts. Only completed recipes establish static witnesses.',
    'Template UNSAT, timeouts, and constructor failures are not general physical impossibility proofs.',
    'Earlier D15/19/23/27 representatives retain their original evidence and search histories.',
    'Within the adopted four-site C4 orbit family, N is a multiple of4; the older d5D15 center is an explicit exception.',
    'This orbit arithmetic is a design-rule consequence, not a growth formula in D.',
    'Five-size counts do not establish a maximum-capacity scaling law or an arbitrary-D theorem.',
    'Scope is the Clifford/Y proxy and specified noise model. Actual T fidelity and full circuit distanceD are not certified.',
    'Zero observed accepted errors do not establish zero stochastic error probability.',
    'See METHOD_EN.txt, exploration_summary.json, layouts/, validation/, attempts/ and check_evidence/.',
    'Ten-panel PNG/PDF/SVG and source-linked comparison: ../ic_verified_ten_panel_20261210/.',
    'Local only; no commit or push.']
(out/'REPORT_EN.txt').write_text('\n'.join(report)+'\n')
memo=wd/'code/docs/multiplexing_paper_notes_20261209.txt';marker='D31 확장 실험 완료 — 2026-12-10'
if marker not in memo.read_text():
    lines=['', '',marker]
    for c in cases:
        k=c['counts'];lines += [f"  d{c['d']} D31: {c['N']}/{c['N']}곳, 코너{k['corner']} + 변{k['edge']} + 내부{k['interior']}.",
            f"  IC100만회 적어도1곳 통과{c['IC_at_least_one_passed']}, 개별IC 평균{c['individual_IC_acceptance']:.12f}.",
            f"  adaptive10000회 수락{c['accepted']}({c['accepted']/100:.2f}%), 수락논리오류{c['accepted_errors']}, 승자없음{c['no_passing_IC']}."]
    for c in cases:
        layout=read(wd/c['layout_path'])
        canonical=[next(site for site in layout['layout']['selected'] if site['job']==job and site['turn']==0) for job in layout['canonical_jobs']]
        lines.append(f"  d{c['d']} 최종 canonical (job,origin): "+str([(site['job'],site['origin_xy']) for site in canonical]))
    lines += ['  even-even 비반사 C4, 네 코너 유지, 전체IC 데이터·측정보조 support Manhattan 간격>=2.',
        '  후보군 d3 361orbit / d5 267orbit에서 기하 최대72/28. 무제약 최대용량이 아니다.',
        '  d5 원래job1169의 (45,15)가 고정출력논리의 데이터와 기존local flag 측정보조 역할을 겸해 constructor 충돌.',
        '  기존의 다른24곳을 유지하는 1orbit 교체 후보는0개였다. 임의 재배치 전체의 불가능 증명은 아니다.',
        '  원래 grown/ablated local 역할·안정자와 고정논리의 호환성으로267orbit 중16개 제외,251개에서 동일 MILP목적을 적용했다.',
        '  새28개 후보를 선택해 별도IC100만회 및 전체직접Escape를 검증했다. 원래28개 IC결과와 합산하지 않는다.',
        '  회로 설계 단계의 위치선택 갱신이며, IC가 된 상태를 이동한 것이 아니다. 각 최종IC자리에서 그대로Escape한다.',
        '  d5 원본·filtered geometry 및 실패회로 증거는 모두 보존했다. 최종 배치는 compatible/selection.json으로 추적한다.',
        '  d3 job1554 t3000은 단일오류오복호16/미검출1/반대논리충돌15로 거부했다. 최종 수용에는 독립된 통과회로만 쓴다.',
        '  d5 job468은 첫 국소template 탐색에서UNSAT였으나 검증된 변 연결을 참고한 t8000에서 단일오류 세 항목0으로 통과했다.',
        '  따라서 선택적template의UNSAT와 위치 자체의불가능을 구분한다. 기하·정적성공도 실제오류검사를 대신하지 않는다.',
        '  최종 검증 개수는 위 결과이며, geometry_only 입력 플래그 대신 완료된 validation 증거로 판정한다.',
        '  D31 공통 하드웨어1977개=표준surface used_set+원본d5 네코너 회로 자원.',
        '  모든 비코너의 회전된 전체 회로가 표준D31 used_set 안이다. 코너의 기존 돌출은 허용된 구조.',
        '  측정 family와 schedule 유지: d3 변[3,2], 내부[3,3,2], d5[5,2].',
        '  grown k1, final static d3k1 / 원본d5k2. 교환성·전체입력syndrome·signedXYZ 확인.',
        '  모든 canonical 물리회로의 단일DEM오류 수락오복호/미검출/반대논리충돌0.',
        '  별도 exact backward Pauli propagation으로 signedXYZ를 검증했다.',
        '  모든 승자 분기의 실제ICprefix, winner데이터 비초기화, 무잡음256, 투영fullDEM 일치, 교차IC오류 부재.',
        '  p=1e-4, gap>=20, 실제 통과자 중 균일 승자 선택, 기존 이상적 무시간 패자Reset.',
        '  큰 패치로 기존 seam 전체를 평행이동한 template는 충돌 또는 시간 제한을 보일 수 있다.',
        '  국소 template 제약만 남기거나 다른 검증 연결을 참고하고, 해결된 첫 graft를 고정해 마지막 경계를 다시 풀었다.',
        '  이는 설계 탐색의 변경이며 실행 중 상태 이동이나 측정 구조 추가가 아니다.',
        '  중간 SAT 해와 독립성/rank까지 통과한 최종 해를 구분한다. 모든 물리 검증은 별도로 통과해야 한다.',
        '  template UNSAT는 해당 탐색군만의 결과, timeout은 미확정이며 위치 불가능 증명이 아니다.',
        '  기존D15/19/23/27 결과는 원래 증거 재사용이며 새로운 샷을 추가하거나 합산하지 않았다.',
        '  현재 C4 4원소orbit 설계에서는 N=4m이다. 기존d5D15의 중앙1개 예외는 N=4m+1이며 D에 대한증가공식은아니다.',
        '  공통 구성 원리와 크기별 실제 탐색 범위·선택 이력은 구분한다. N(D) 일반식·임의D 정리를 주장하지 않는다.',
        '  관측오류0은 오류율0 증명이 아니다. Clifford/Y proxy이며 실제T충실도·전체회로거리D 인증은 별도.',
        '  기존d3D15의 adaptive 수락오류1도 통합 보고서에 그대로 유지했다.',
        '  근거: code/docs/ic_d31_extension_20261210/{summary.json,METHOD_EN.txt,REPORT_EN.txt,exploration_summary.json,check_evidence/}.',
        '  10패널: code/docs/ic_verified_ten_panel_20261210/ic_direct_escape_d3_d5_D15_D19_D23_D27_D31.png/pdf/svg.',
        '  로컬 연구만 갱신. 게시README·이전 증거 보존, commit/push하지 않음.']
    with memo.open('a') as f:f.write('\n'.join(lines)+'\n')
for p in (root/'AGENTS.md',wd/'AGENTS.md'):
    t=p.read_text()
    t=t.replace('D23=24곳, D27=48곳입니다.',f"D23=24곳, D27=48곳, D31={cases[0]['N']}곳입니다.")
    t=t.replace('D23=16곳, D27=20곳입니다.',f"D23=16곳, D27=20곳, D31={cases[1]['N']}곳입니다.")
    bullet=f"- D31(2026-12-10)은 d3 {cases[0]['N']}곳, d5 {cases[1]['N']}곳의 IC·같은 상태·같은 자리 직접 Escape 및 모든 승자 분기를 검증했습니다. D15~31 통합 그림과 크기별 탐색 범위 차이는 연구 메모의 D31 절을 확인합니다.\n"
    if bullet not in t:t=t.replace('- 회전대칭·간격 등',bullet+'- 회전대칭·간격 등',1)
    p.write_text(t)
evidence=out/'check_evidence';evidence.mkdir(exist_ok=True)
shutil.copyfile(__file__,evidence/'finalize_d31_research.py')
snapshot=evidence/'final_sources';snapshot.mkdir(exist_ok=True)
paths=list((wd/'tests').glob('*d31*20261210.py'))+[wd/'tests/test_ic_verified_ten_panel_20261210.py',
    *[wd/'tests'/name for name in ('ic_site_atlas_20261126.py','ic_corner_inclusive_20261126.py',
    'ic_d5_d23_free_initialization_sat_20261209.py','ic_site_atlas_sat_20261126.py',
    'ic_site_atlas_cryptosat_20261126.py','test_ic_d5_d23_recheck_20261209.py','ic_d5_spaced_branches_20261209.py')]]
sources={}
for p in paths:shutil.copyfile(p,snapshot/p.name);sources[str(p.relative_to(wd))]=sha(p)
for path in sorted((wd/'code/src').rglob('*')):
    if path.is_file() and path.suffix in ('.py','.json'):
        dest=snapshot/path.relative_to(wd);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);sources[str(path.relative_to(wd))]=sha(path)
logs=[]
for p in sorted((wd/'.collab/checks').glob('*/*/command.json')):
    if not any(x in p.read_text() for x in ('d31','ten_panel')):continue
    dst=evidence/'cli'/p.parent.parent.name/p.parent.name
    shutil.copytree(p.parent,dst,dirs_exist_ok=True);logs.append(str(dst.relative_to(out)))
attempts=[]
for p in sorted((out/'attempts').glob('d*/*/result.json')):
    r=read(p)
    attempts.append(dict(path=str(p.relative_to(out)),sha256=sha(p),d=r['d'],job=r['job'],tag=r['tag'],
        completed=r.get('completed'),passed=r.get('passed'),status=r.get('status'),error=r.get('error'),
        search_stages={stage:{key:value for key,value in info.items() if key in
            ('solver_status','solver_message','feasible','dependency_cuts','required_template_checks',
             'reference_initialization','preparation_guidance_restricted','restricted_UNSAT')}
            for stage,info in r.get('construction',{}).items() if stage.endswith('_search')},
        single_faults=r.get('audit',{}).get('single_faults')))
assert all(r['completed'] for r in attempts), 'Resolve or explicitly document unfinished exploratory processes before finalizing.'
known={sha(p) for p in evidence.rglob('*.py')}
assert all(read(out/r['path'])['source_sha256'] in known for r in attempts)
(out/'exploration_summary.json').write_text(json.dumps(dict(attempts=attempts,
    statuses=dict(Counter(r['status'] for r in attempts)),
    interpretation='Search failures and timeouts are not general no-go proofs. Intermediate SAT assignments are not final witnesses.'),indent=2)+'\n')
artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p!=evidence/'manifest.json'}
(evidence/'manifest.json').write_text(json.dumps(dict(completed=True,source_sha256=sources,
    artifact_sha256=artifacts,cli_logs=logs,all_output_local=True,committed_or_pushed=False),indent=2)+'\n')
ce=combined/'check_evidence';ce.mkdir(exist_ok=True)
(ce/'manifest.json').write_text(json.dumps(dict(completed=True,
    source_sha256=s['source_sha256'],
    artifact_sha256={str(p.relative_to(combined)):sha(p) for p in sorted(combined.rglob('*')) if p.is_file() and p!=ce/'manifest.json'},
    d31_manifest=str((evidence/'manifest.json').relative_to(wd)),d31_manifest_sha256=sha(evidence/'manifest.json')),
    indent=2)+'\n')
print(json.dumps(dict(D31_sites=[c['N'] for c in cases],accepted=[c['accepted'] for c in cases],
    errors=[c['accepted_errors'] for c in cases],checks=len(logs),artifacts=len(artifacts))))
