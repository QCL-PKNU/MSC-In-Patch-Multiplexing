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

## 연구 코드에서 확인된 사항 (수정하지 않음)

- `_shared_qubit_sampler.py`: escape 회로 4개가 모두 코너 0의 큐빗에서 실행된다. 또 escape가 노이즈 없는 MPP로 시작해서, IC 단계의 오류가 escape로 전달되지 않는다.
- 공유 패치 IC 회로는 단독 회로보다 TICK이 2개 많다(41 vs 39). 그래서 코너 하나의 폐기율이 약간 높다(d1=3, p=5e-4에서 16.30% vs 15.59%). 코너들끼리는 독립이다.
- `run_experiment.py`의 Life of cultivation 비용: 4c 비용에 `4 *`가 한 번 더 곱해진다(공유 패치 전제와 맞지 않음).
- `verify_best_of_4.py`는 디코딩 없이 observable을 세므로, 오류율이 약 0.5로 나온다. 오류율 검사는 의미가 없다.
- `run_4corner_benchmark.py`의 Interleaved(`HardwareCultivationSampler`, 1816q) 결과는 p=1e-3에서 폐기율 1.95%, 오류율 0.49로 나온다. 공유 패치(23.9%, 2.6e-3)와 크게 다르고, 오류율은 무작위 수준이다. 예전 샘플러가 현재 코드와 맞지 않는 것으로 보인다. 고치기 전에는 비교 기준으로 쓰지 않는다. 2B 결과는 공유 패치 샘플러만 썼다.
