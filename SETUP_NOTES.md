# 실행 환경 메모 (CodexvsClaudeCode_v2)

- 작성: 2026-10-12, Claude Code
- 원본: `MagicStateCultivation_ClaudeCode_v15`를 `cp -a`로 그대로 복사한 뒤, 아래 항목만 고쳤다.
- 회로(`circuits/`), 통계(`stats.csv`, `code/assets/`), 로그(`code/run_*.log`), 그림은 원본과 같다.

## 원본과 달라진 점

| 대상 | 변경 | 이유 |
|---|---|---|
| `code/.venv/` | 새로 생성 (Python 3.12.3) | 복사돼 온 가상환경에 `python` 실행 파일이 없었고, v14 경로 기준으로 만들어져 있었음 |
| `code/requirements-lock.txt` | 새 파일 | v15 가상환경에 있던 패키지 버전을 그대로 고정 (stim 1.14.0, sinter 1.14.0, pymatching 2.3.1, chromobius 1.1.1, numpy 1.26.4 등) |
| `code/.venv/lib/python3.12/site-packages/project_src.pth` | 새 파일 | `code/src`를 자동으로 import 경로에 넣음 (`PYTHONPATH` 없이 `import cultiv, gen, latte` 가능) |
| `code/step1_make_circuits`, `step2_collect`, `step3_plot` | `cd "$(git rev-parse --show-toplevel)"` 삭제, 가상환경 `bin`을 `PATH` 맨 앞에 추가 | git 저장소가 없거나 프로젝트 루트에 git을 만들면 엉뚱한 폴더로 이동함. 시스템 python3에는 stim/sinter 1.15.0이 깔려 있어 버전이 섞이는 것을 막음 |
| `code/step*`, `code/tools/*` | 실행 권한 추가 | 복사본에 실행 권한이 없었음 |
| `code/verify_best_of_4.py` | 회로 검색 위치를 `/Users/gimdongmin`에서 프로젝트 루트로 변경 | Mac 전용 경로 |
| `code/src/cultiv/_decoding/_twirl_intercept_sampler.py` | `FlipSimulator.reset()`이 없으면 시뮬레이터를 새로 만듦 | 배포된 stim 1.14.0/1.15.0 모두 `reset()`이 없어 `twirl_intercept_*` 디코더가 두 번째 batch에서 멈췄음. 새로 만든 시뮬레이터는 reset과 같은 초기 상태라 물리 계산은 같음 |
| `code/run_4corner_benchmark.py` | `sampler.num_qubits[0]`를 `sampler.num_qubits`로 변경 | 샘플러가 3/30에 바뀌어 list가 아니라 int를 반환함 |

시스템에는 GNU parallel 20231122를 apt로 설치했다(`step1_make_circuits`에 필요). inkscape는 설치하지 않았다. 그래서 `step3_plot` 마지막의 SVG→PNG 변환은 건너뛰지만, 저장된 PNG가 이미 있다.

## 실행 방법

모든 스크립트는 `assets/...` 같은 상대 경로를 쓴다. **반드시 `code/`에서 실행한다.**

```bash
cd code
.venv/bin/python -m pytest src                 # 단위 테스트 471개, 약 4분
.venv/bin/python run_experiment.py             # 전체 실험 (Part 2b가 2B shots, 수십 시간)
./step1_make_circuits                          # 회로 생성, 약 1분, out/circuits/
./step2_collect                                # 통계 수집, 원래 설정은 수 주 걸림
./step3_plot                                   # 그림 재생성
.venv/bin/python add_d5_ci_shading.py          # 그림 스크립트 3종도 같은 방식
```

가상환경을 활성화하려면 `source code/.venv/bin/activate`를 쓴다. 활성화하면 `python`, `sinter`, `stim`이 모두 프로젝트 버전이 된다.

## 주의

- `run_experiment.py`, `step2_collect`, `step3_plot`, 그림 스크립트는 `assets/stats.csv`, `assets/gen/*` 같은 **고정 경로에 덮어쓴다.** 새 실험 전에 출력 경로를 바꾸거나 기존 파일을 보관한다.
- `step2_collect`는 `assets/stats.csv`에 이어 쓴다(resume). 같은 작업이 이미 있으면 아무것도 하지 않는 것처럼 보인다.
- 시스템 `python3`(stim 1.15.0)로 실행하지 않는다. 항상 `code/.venv`를 쓴다.
- `assets/gen/future-comparison.png`, `historical-comparison.png`: 저장된 `assets/emulated-historical-stats.csv`는 `-partial.csv`와 같은 일부 데이터다. 그래서 다시 그리면 future-comparison은 빈 그래프가 되고, historical-comparison에서는 "2024 This Work" 곡선과 CNOT 비교선이 빠진다. `step2_collect`의 마지막 단계(`tools/write_historical_data_csv.py --in assets/stats.csv`)로 다시 만들면 "This Work" 행 94개가 생기는 것을 확인했다. 다만 저장된 파일을 덮어쓰는 일이라 하지 않았다.

## 검증 결과 (2026-10-12)

`code/`를 별도 폴더에 복제해 실행했다. 복제본도 같은 가상환경을 쓴다. 그래서 이 폴더의 결과 파일은 바뀌지 않았다.

| 항목 | 결과 |
|---|---|
| `pytest src` | 471 passed (수정 전에는 `_twirl_intercept_sampler_test` 1개 실패) |
| `step1_make_circuits` | 57개 회로 생성, 58초. 저장된 `circuits/`와 이름이 같은 39개는 바이트 단위로 동일 |
| `step2_collect` (shot 수 축소: max_shots 2000, max_errors 10) | 11종 디코더, 87개 작업 모두 정상 종료. 다시 만든 `emulated-enumeration-stats.csv`는 저장본과 값 동일 (24개 항목) |
| `step3_plot` | 정상 종료. 23개 그림 중 20개가 원본과 픽셀 동일. `cultivation-lifetime`은 무작위 샘플링이라 약간 다름. `historical-comparison`·`future-comparison`은 위의 partial CSV 때문에 다름 |
| `run_experiment.py` (E2E 20k shots, intercept 50, lifetime 10240으로 축소) | Part 1~6 모두 정상 종료. Part 1/1.5(200k shots)와 Part 2b는 `run_2B.log`와 통계 오차 범위 안에서 일치 |
| 그림 스크립트 3종 | 정상 종료. 결과 PNG가 v15와 바이트 동일 |
| `verify_best_of_4.py` | 정상 종료 (모든 검사 PASS) |
| `run_4corner_benchmark.py` (shot 수 축소) | 수정 후 정상 종료 (13분). 다만 Interleaved(1816q) 쪽 결과는 신뢰할 수 없음 (아래 참고) |
| `tools/*` 10개 | `--help` 정상 |

## 외곽 연결 작업 메모 (2026-11-09, collab 20261108-224755-7bd1d3, 독립 코드 검토 전)

- 새 코드는 `code/src/cultiv/_outer/`에 있다.
- 산출물은 `code/assets/gen/lifetime_cost/outer/`에 있다.
- 상세 설명은 `code/docs/outer/README.md`, Φ 보조정리는 `phi_lemma.md`를 본다.
- 내부 소스·기존 테스트·내부 산출물·외곽 초안 39개·snapshot은 c90e179과 바이트가 같다(`freeze_record.json`, `git diff` 빈 결과).
- 생성 노드는 `./collab.sh check pytest-packing --target 'code/src/cultiv/_outer/_run_test.py::<node>'`로 실행한다. 독립 셀의 노드는 병렬로 돌려도 된다(노드별 잠금).
  - 순서: freeze/audit → retry(8) → circuit(8) → conversions(8) → dimension(d3, d5; 36단위씩, 단위마다 저장·재개) → cell / selection / p2_comparison → packing → manifest.
- 지문은 레코드 종류별이다(`_store.KIND_SOURCES`). 한 모듈을 고치면 그 모듈을 나열한 종류만 다시 만들면 된다.
  - 실측(2026-11-09): retry d3 셀당 약 4–12분, d5 셀당 약 6–16분(단일 프로세스). conversions 셀당 약 90–110초(16 프로세스).
- 상태 줄은 `_artifacts.status`에서 도출한다.
  - `full_goal_complete=false`. C_full이 사용자 결정 대기 중이기 때문이다.
  - 그 밖의 단계별 상태와 차단 사유는 manifest가 쓰는 status 레코드에 있다.
- R2 인증은 평가 체인(`default_chain`)에서 한 Clifford·Y proxy 논리 항등·IF-3 계측기 인증이다. T 충실도 주장이 아니다.

### 단계 B (2026-11-10)

- 위 메모(순서·지문·실측)는 단계 A까지의 legacy 생성기 기준이다. 현재는 아래가 적용된다.
- legacy 레코드 181개는 `outer/legacy/dda9b4474543a938ea7c000e/`에 `provenance_unverified_legacy`로 보관했다. 증거로 읽지 않는다.
- 생성 노드는 `code/.outer_snapshots/<id>/`의 읽기 전용 snapshot 프로세스에서 돈다. 레코드는 `outer/v2/`에 snapshot id·종류별 import closure 지문·입력 digest와 함께 저장된다.
  - 노드 실행 중에 worktree를 고쳐도 그 노드의 결과에는 영향이 없다. 고친 모듈이 어떤 종류의 closure에 들어 있으면 그 종류의 레코드만 비현재가 된다.
  - `_store.py`, `_provenance.py`, `_nodes.py`는 거의 모든 종류의 closure에 들어 있다. 이 파일을 고치면 대부분 다시 생성해야 한다.
- 순서는 `code/src/cultiv/_outer/_run_test.py`의 docstring을 따른다. 레거시 writer lock이 하나라도 잡혀 있으면 노드는 시작하지 않는다.
- 노드 로그는 `code/.outer_locks/v2/logs/`, 진행 기록은 `code/.outer_locks/v2/progress.jsonl`에 남는다.

### 네 방향 범위 (plan-16/19/20, 2026-11-10)

- 상단 전용 v2 레코드는 historical이다. current view에서는 숨겨진다. `_store.get_historical`로만 읽는다.
- noisy prefix 비교는 생산자 ID 정규형(`_noisy_projection`)으로 한다.
  - 열린 조각 OBSERVABLE_INCLUDE 줄은 문자 비교에서 뺀다. 대신 기록 보존을 검사한다(사용자 답변).
  - 기준 관계는 `ic_output_logicals`의 균일 문자가 아니다. sampler 컴파일 E2E 회로에서 역전파로 구한 경계 Pauli(`fragment_flow_provenance`)를 쓴다.
  - ②(외곽 계약 반영)는 네 방향 생산(S7)까지 `pending_contract`다.
- 등록된 four kind와 fork 3개, 허용 수정 모듈 5개는 `_four_status_test::test_r0_allow_list`가 확인한다.

## 연구 코드에서 확인된 사항 (수정하지 않음)

- `_shared_qubit_sampler.py`: escape 회로 4개가 모두 코너 0의 큐빗에서 실행된다. 또 escape가 노이즈 없는 MPP로 시작해서, IC 단계의 오류가 escape로 전달되지 않는다.
  - 2026-10-19 메모: 승자별 Escape 물리 위치는 수정됨(d3 485q, d5 510q). IC↔Escape 경계는 그대로였다.
  - 2026-10-26 메모(연결 구조 도입): 직접 E2E `sample()`은 이제 코너마다 원본 `make_end2end_cultivation_circuit(qubit_transform=L_c, _skip_layer_optimization=True)`로 IC chunks+Escape chunks를 하나의 chunk flow로 컴파일한 회로 C_c를 쓴다. IC 측정 수(d3 14, d5 93) 뒤 첫 Escape 게이트 직전 TICK에서 prefix/suffix로 나누고, 네 코너의 noiseless prefix를 interleave한 뒤 노이즈를 1회 적용해 IC를 실행하며, 승자 선택 후 패자 코너 IC 큐빗을 R로 비우고 승자의 noisy suffix(IC 측정 기록 참조는 병합 위치로 재매핑)를 이어서 실행한다. 디코더는 전체 N_c(노이즈 적용 C_c)의 desaturation 디코더이고, 입력은 [승자 IC 검출기(모두 0), suffix 검출기]이다.
    - 노이즈 스케줄 변경: (1) IC 끝·Escape 시작의 noiseless MPP 층 제거, (2) Escape를 layer 최적화하지 않으므로 TICK 수가 기존 최적화 단독 Escape보다 많다(테스트 보고서 r5_schedule 실측: d3 prefix 41 TICK, suffix 127 TICK vs 기존 최적화 단독 Escape 91(c0)/115(c1); d5 prefix 96, suffix 155 vs 111(c0)/139(c1)), (3) IC 중 idle 노이즈는 기존 merged IC와 같은 방식(1회 적용), (4) 승자의 IC 전용 큐빗(예: d3 cat-check 보조 큐빗)도 suffix 동안 idle DEPOLARIZE1을 받는다(원본 E2E와 같은 스케줄, 기존 단독 Escape에는 없던 대상; d3 코너당 1큐빗, d5 코너당 2큐빗), (5) 확장 packed-plane 위치 가용성은 여전히 미검증 가정이다.
    - 패자 Reset 시점: 승자 선택 후 `R(패자 IC 큐빗)`을 TICK·노이즈 없는 별도 층으로 suffix 첫 층(성장 RX/R) 직전에 실행한다(기존 버전과 같은 시점). Escape가 재사용하는 패자 큐빗(d3 코너당 37~39, d5 105~106)은 R 뒤 성장/round 초기화로 다시 리셋되며(중복 초기화, 물리 비용은 범위 밖), 재사용되지 않는 패자 큐빗(d3 6~8, d5 20~21)은 R 뒤 방치되고 노이즈를 받지 않는다.
    - 경계 검출기: 첫 hybrid round에서 IC-stage flow와 융합된 검출기는 coord[4]=-9로 표시되어 디코더가 폐기한다(재선택 없음; d3 코너당 6개, d5 18개). 이 검출기의 발화만으로 오류 시점을 IC 또는 Escape로 단정할 수 없다.
    - 디코더 DEM 검증 주의: 실행 스트림(병합 IC+R+suffix)의 DEM을 N_c DEM과 비교할 때 두 회로를 모두 flatten해야 한다(stim은 REPEAT 블록 안팎의 같은 증상 오류를 합치지 않음). 또 타 코너의 OBSERVABLE_INCLUDE는 IC 기여만 있는 미완성 observable이라 비결정적이므로 분석 전에 제거한다(코너 c 디코더와 무관).
    - 승자 선택은 prefix에 실제로 존재하는 코너 c의 모든 검출기(chunk 내부 검출기 포함)를 사용한다. 기존 코드와 IC-only 경로(`sample_ic_only`, `sample_ic_intercept_twirl`, `sample_e2e_with_1c_escape`)의 판정은 coord[4]==-9인 flow 검출기만 보고 3좌표 chunk 내부 검출기는 세지 않는다. IC-only 경로의 의미는 이번 작업에서 바꾸지 않았으므로 두 경로의 폐기 기준이 다르다(후속 과제).
    - 기존 2B 결과 CSV·`run_2B.log`는 분리 컴파일 구조로 얻은 것이므로 새 구조와 직접 비교할 수 없다. 새 통계는 수집하지 않았다.
    - 후속 과제: `run_experiment.py`의 `_D15_QUBITS_4C = {3: 462, 5: 484}`는 현재 샘플러의 485/510과 다르다. `HardwareCultivationSampler`의 분할점(마지막 -9 검출기 뒤 TICK)은 연결 구조에서 Escape 안의 -9 검출기까지 포함하므로 그대로 쓸 수 없다. suffix TICK 최적화, 즉시 중단 스케줄러, fault distance, 비용 계산은 범위 밖이다.
- 공유 패치 IC 회로는 단독 회로보다 TICK이 2개 많다(41 vs 39). 그래서 코너 하나의 폐기율이 약간 높다(d1=3, p=5e-4에서 16.30% vs 15.59%). 코너들끼리는 독립이다.
- `run_experiment.py`의 Life of cultivation 비용: 4c 비용에 `4 *`가 한 번 더 곱해진다(공유 패치 전제와 맞지 않음).
  - 2026-10-27 메모(collab 20261027-095234-748f73, Phase I): Part 6은 교체됐다. 이전 Part 6(IC-only `merged_cult_instructions` 층별 생존, 전체 패치 `_D15_QUBITS_4C` 과금, 추가 `4 *`, 4코너 평균을 "1-corner"로 표시, 최종 그림)은 삭제되고 `collect_lifetime_cost_data(layout='paper')`가 `cultiv._lifetime_store`로 shot 단위 무손실 기록을 저장한다(그림 없음, 기존 디렉터리는 manifest가 일치할 때만 재개, 덮어쓰기 없음). 비용은 upstream `make_lifetime_plot.py`(commit 871e68ff…, SHA-256 02952e82…29a98, 로컬 바이트 동일; lifetime-cost 참조에만 해당)의 누적 R/RX 활성 큐빗 적분을 shot별로 적용한 것이고(`cultiv._lifetime_cost`), Single은 같은 스케줄·노이즈·디코더의 코너 0 `N_0` 단독 실행이다(논문 설정 Single 아님). `_D15_QUBITS_4C`는 Part 3/5에서 그대로 쓰이며 바뀌지 않았다. 상세: `code/docs/lifetime_cost_experiments.md`.
  - 같은 작업의 Phase-I 조사 산출물: `cultiv/_ic_packing.py`(IC 사각형·경계 B449/B481/Hull/H4E2E·배치 가능성·footprint), `cultiv/_construction/_inset_tip_interface.py`(안쪽 배치 P1/P2에 대한 stabilizer 수준 접합 탐색·witness), `cultiv/_phase1_artifacts.py`(닫힌 아티팩트 인벤토리, `code/assets/gen/lifetime_cost/phase1/`). 상태 줄은 `original_inward_d15_objective: INCOMPLETE`, `inset15_production: not_started`이다. 여섯 인스턴스 탐색은 모두 완전 배정 상한(5000)에서 해 없이 멈췄고(`candidate_limit`, 미결), 안쪽 배치용 Escape 회로·`layout='inset15'` 실행 경로는 존재하지 않는다. 검증은 `./collab.sh check pytest --target …`로만 수행한다(조사 실행 테스트 `_ic_packing_run_test.py`, `_inset_tip_interface_run_test.py`는 아티팩트 생성기이며 `::` 단위로 나눠 호출).
  - `SharedQubitCultivationSampler._run_escape_on_copy`는 `FlipSimulator.copy()`를 seed 없이 쓰므로 suffix 노이즈가 재현되지 않는다(기존 `sample()`의 통계적 의미에는 영향 없음). `LifetimeCostSampler.run_escape`는 같은 명령 순서를 batch RNG에서 뽑은 코너별 seed로 `copy(seed=…)`하여 기록을 재현 가능하게 한다.
  - 저장 디렉터리의 재개·후처리는 manifest의 `static_map.json`·회로 파일 해시와 생성 식별자(`generation_identity`: 설정 해시 + lifetime 소스 fingerprint + 회로 해시 + static map 해시 + 레코드 dtype)를 매번 검증한다. 식별자가 다른 고아 part, `batches/` 안의 이질 파일, 변조된 static map/회로는 아무것도 쓰지 않고 거부한다(파일 바이트 보존). 샘플러와 `RunConfig`의 생성 파라미터(dcolor·dsurface·basis·r_growing·r_end·inject_style·noise_strength·layout)가 다르면 파일 생성 전에 `SamplerConfigMismatch`로 거부한다. 마지막 batch는 `shots % batch_size`만큼 짧을 수 있고 그 범위는 manifest에 고정된다.
  - 2026-10-28 메모(collab plan-10, paper 4-corner packing Stage 0): `cultiv/_patch_packing.py`(기준 좌표·단계 집합·envelope 최소성·승자 유형·P_c/P*), `cultiv/_construction/_common_interface.py`(직사각형 코드·정확 거리·이상 채널 signed 인증서·필드 분류·비운반 판정·G5 전환 창 회로), `cultiv/_packing_artifacts.py`(닫힌 아티팩트 계약, `code/assets/gen/lifetime_cost/packing/`, 21개 파일 packing 전용 fingerprint). paper 배치(inward shift 없음)를 그대로 쓰며 packed 회로·공통 인터페이스·이웃 연산·비용은 없다. 상태 줄: `stage0_complete: true`(2026-10-28 두 check 실측 기준, 독립 코드 검토 전), `full_goal_complete: false`, `next_stage_implementation_approved: false`. 상세: `code/docs/lifetime_cost_experiments.md` §9.
    - 생성기는 `./collab.sh check pytest-packing --target …_run_test.py::…`로 따로 실행한다. 위 fingerprint 대상 파일(생성기 포함)을 고치면 모든 packing 아티팩트를 다시 만들어야 한다(공통 인터페이스 16개 노드 약 7초, geometry d3+d5+manifest 약 102초; geometry는 production 샘플러를 빌드한다).
    - 검증은 사용자 결정으로 두 check(각 300초, 같은 고정 대상 3개)로 나뉜다: `pytest`(기존 7개 대상, 23개 지표, 271.5~289.7초 실측)와 `pytest-packing`(신규 수용 3개, 6개 지표, 약 20초 실측). 기존 check의 여유가 작아 부하에 따라 시간 초과가 날 수 있다.
    - check 분할 후속 작업(plan-03)에서 `_common_interface.py`, `_packing_artifacts.py`, `_patch_packing.py`를 고쳐 아티팩트 21개를 전부 다시 만들었다(복원한 snapshot 해시와 달라진 이유): F_S 증거를 tracker와 독립적인 GF(2) 계수 검사와 `has_flow(I→s·P)` signed 소속 검사로 검증(TableauSimulator는 보조), 승인된 기존 S_sync 식과 패리티 기반 대체 스케줄의 비교(`literal_formula_comparison`, 대체 스케줄은 사용자가 승인한 비교 조사 대상일 뿐 채택·비운반 인증 아님), IC·Escape 단계별 2큐빗 게이트 간선 저장과 재계산.
  - 2026-10-30 메모(collab plan-12, Stage 1 후보 회로 검증 2회차, 구현 결과는 독립 검토 전): `cultiv/_packed_contract.py`, `cultiv/_construction/_packed_certification.py`, `_packed_normalisation.py`, `_packed_realisation.py`, `cultiv/_stage1_artifacts.py`. 아티팩트는 `code/assets/gen/lifetime_cost/packing_stage1_r2/`(78개, fingerprint = Stage-0 21개 + Stage-1 소스 6개)이며, impl-01의 `packing_stage1/`은 바이트 그대로 두고 verify 대상에서 뺐다(결론 철회). 상태 줄: `no_transfer_certification: unresolved_followup`, `adopted_candidates: none`, `full_goal_complete: false`, `input_contract: k1_contract_kept`. 결과: d3 12칸 `candidate_failed_within_family`(승인 후보군 안에서만의 결과), d5 12칸 `unresolved:input_contract`(실제 Escape 출력은 k_act = 1이지만 정적 타일 코드보다 기록으로 값이 정해지는 Z형 안정자가 하나 많다; 계약 수정은 사용자 판단 대기). 상세: `code/docs/lifetime_cost_experiments.md` §10.
    - 생성기는 `./collab.sh check pytest-packing --target …_packed_normalisation_run_test.py::test_…`로 노드별 실행한다(순서: contract, r2 → cell 24개 → best/slices/opp → fixtures → manifest). 세그먼트 창·OPP 행·slice 진단은 spawn 작업 프로세스 8개로 병렬 계산한다(`_packed_normalisation.parallel_map`). fingerprint 대상 소스를 고치면 78개를 모두 다시 만들어야 한다(2026-10-30 실측: check 호출 약 12회, 호출당 55~243초, 동시 실행 2~3개).
    - 수용 검사 `_stage1_artifacts_test.py`의 재계산 대조(d3 rect c0/c1/c2)가 병목이었다(직렬 206초 → 병렬 65초, 테스트 전체 240초 → 99초). 구간별 시간은 검사 로그 폴더의 `stage1_artifact_problems.json`에 남는다.
    - plan-14~16 보완(구현 결과는 독립 검토 전): 경로 판정은 두 단계다(모든 필수 검사 레코드의 증거 오류 → `tool_failure`, 아니면 유효한 과학 증거에 우선순위 적용, 나머지는 `secondary`). d3 칸은 cell 노드가 `pending_best` cell을 쓰고 `test_best[…]` 노드가 best와 최종 cell(`best_integrated`)을 쓴다. 따라서 생성 순서는 cell → best → slices(최종 cell의 R6 원천 단위를 읽음) → opp → fixtures → manifest다. d5 칸은 best 없이 cell 노드가 곧바로 최종 cell(`input_contract_not_applicable`)을 쓴다. 수용 검사의 재계산 대조는 저장된 cell/best를 읽지 않고 `final_cell_pipeline`으로 pending → best → 통합을 다시 계산하므로 best 계산 시간이 더해진다(2026-10-30 실측 테스트 전체 약 262초; 운영자 확인에 따라 200초 기준은 더 이상 중단 조건이 아니며 시간은 기록만 한다). R14 점유 검사는 실제 승자 입력 W_c.data에서 시작한다(`_packed_realisation.resource_violations`, `compile_gate_stages`와 공유).
    - 코드 리뷰(tests-03) 보완: verifier가 G_tool (i)–(vii) 세부 항목에서 ok/failed를 다시 도출하고, 분석된 모든 창의 m3 불능 증거 행·signed flow와 모든 completed OPP 경로를 실제 회로에서 다시 계산한다(`_stage1_artifacts.run_deep_checks`, 같은 프로세스 안에서는 증거 내용의 SHA-256로 결과를 재사용). R15 Δ의 ok는 세부 증거에서 다시 도출한다. 수용 검사 `test_output_contract`는 contract와 R2 추출 8개 전체를 다시 계산해 비교한다. 생성기 노드의 240초 assertion은 없앴고, 노드 시간은 `stage1_generation_seconds.json`에 기록만 한다. 이 보완 뒤 실측(2026-10-30): 다섯 대상 packing 수용 검사 16개 통과 629.2초(실제 인벤토리 검증 300.8초), 기존 `pytest` 93개 통과 284.6초. OPP 인증서 행 교체 대조는 첫 경로가 아닌 실제 불능 경로(d3 rect c1 p0 paths[16])에 적용한다.
    - 2026-10-30 후속(code-review-04 F1): `_packed_normalisation.evaluate_cell`의 셀당 90초 전체 검사 예산(`FULL_CHECK_BUDGET_S`)을 없앴다. 전체 검사 선택은 `required_full_checks`로 분리했고, 경과 시간은 기록만 하며 세그먼트 증거와 class의 첫 통과 경로만 검사를 멈춘다(회귀: `_packed_normalisation_test.py::test_full_check_selection_ignores_elapsed_time`). fingerprint 변경으로 78개를 다시 만들었고, 휘발·출처 필드만 뺀 과학 digest(`_stage1_artifacts_test.py::test_stage1_science_digest_record`)가 재생성 전후 78개 모두 같다. 실측은 문서 §10.7.
- `verify_best_of_4.py`는 디코딩 없이 observable을 세므로, 오류율이 약 0.5로 나온다. 오류율 검사는 의미가 없다.
- `run_4corner_benchmark.py`의 Interleaved(`HardwareCultivationSampler`, 1816q) 결과는 p=1e-3에서 폐기율 1.95%, 오류율 0.49로 나온다. 공유 패치(23.9%, 2.6e-3)와 크게 다르고, 오류율은 무작위 수준이다. 예전 샘플러가 현재 코드와 맞지 않는 것으로 보인다. 고치기 전에는 비교 기준으로 쓰지 않는다. 2B 결과는 공유 패치 샘플러만 썼다.
