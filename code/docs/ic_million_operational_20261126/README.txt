조건별 100만 회 실제 병렬 IC -> Escape 실험 (2026-11-26)

최종 요약: report.txt / report.json
수치 표: comparison.csv / by_site.csv
그래프: comparison.png / comparison.pdf
배치: layouts.png / layouts.pdf

comparison.csv에는 코너/변/내부별 IC 수를, by_site.csv에는 각 IC의 분류,
그림 번호, 기준점 좌표, 회전 수, 닿는 경계를 기록했다.
layouts의 파랑 C=코너, 주황 E=변, 초록 I=내부이며 점선은 최종 데이터 패치 경계다.
실제 IC 사용 영역이 인접한 두 경계에 닿으면 코너, 한 경계에 닿으면 변,
경계에 닿지 않으면 내부로 분류한다. 코너 인근의 안쪽 배치도 내부에 포함한다.
이 분류는 기하학적 위치이며 Escape 접합 면 개수의 인증이 아니다.

각 d{3,5}_D{15,19,23}/ 폴더:
- manifest.json: 동일 하드웨어, 고정된 최대 후보 배치, 회로 및 소스 해시, 실행 규약
- shard_00..19.npz: 독립 seed 20개 x 실제 시행 50,000회. IC 통과 행렬,
  선택된 승자, Escape postselection 여부, gap, 관측 논리 오류를 저장
- shard_00..19.json: seed, 진행/완료 여부, 재집계 수치, 원시 데이터 해시
- result.json: 1,000,000회 합계, 단계별 탈락, 조건부 수락률, 95% Wilson 구간
- status.json: 실행 상태

기존 10,000회 결과는 code/docs/ic_distance_comparison_20261126/에 보존했다.
이번 1,000,000회에는 그 시행을 포함하지 않았다.
최대 병렬 수는 Escape까지 검증된 고정 후보군 안에서의 최대다.
임의의 새 Escape 설계에 대한 전역 최대를 입증한 결과는 아니다.
d3의 12개는 코너/변/내부 원형 3개 x 네 방향 회전으로 후보를 제한한 결과다.
D가 커졌을 때 추가 위치의 Escape를 탐색하지 않았으므로 수가 그대로다.
위치 분류 보완은 기존 100만 회 원시 결과의 재집계이며 추가 시행은 아니다.

프로젝트의 승인된 검증 경로로 재실행:
./collab.sh check pytest-outer-diagnostic --target tests/test_ic_million_operational_20261126.py
./collab.sh check pytest --target tests/test_ic_million_report_20261126.py

조건별로 독립 실행할 경우의 예:
./collab.sh check pytest-outer-diagnostic --target 'tests/test_ic_million_operational_20261126.py::test_million_trials[d3_D15]'
동일하게 d3_D19, d3_D23, d5_D15, d5_D19, d5_D23을 선택할 수 있다.

완료된 shard는 실행 규약 및 원시 데이터 해시 일치를 확인한 뒤 재사용한다.
미완료 shard는 고정된 해당 seed로 처음부터 다시 계산한다.
생산 회로/복호기를 변경하지 않았으며 Monte Carlo 시행만 독립 프로세스로 나눴다.
샘플러 호출 순서, batch size, Stim/NumPy/Python 버전은 manifest에 기록했다.

해석: 전체 수락률과 통과한 출력의 논리 오류율은 별개다.
Clifford/Y 대리 시뮬레이션이며 직접 T-state fidelity를 측정하지 않았다.
자세한 물리·연구 범위의 한계는 report.txt 및 report.json에 있다.
