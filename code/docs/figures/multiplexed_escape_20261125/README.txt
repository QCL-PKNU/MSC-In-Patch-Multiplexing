현재 구현의 병렬 IC → 위치별 승자 선택 → Escape 그림 (2026-11-25)

multiplexed_escape_timeline: 요청한 세 시간 단계의 전체 과정.
multiplexed_escape_graft_detail: 각 분기의 접합부와 ablation 이후 체크 확대.
PNG는 미리보기, SVG/PDF는 확대·편집·인쇄용이다.

기준: 연구용 DirectGraftEscapeSampler의 기본 배치, d1=3, D=15, 회전 0.
물리 좌표 원점: corner (0,0), edge (6,6), interior (8,0).
표시 좌표는 u=(x+y)/2, v=(x-y)/2로 모든 패널에 동일하게 변환했다.
공통 패치의 점선 기준선과 원래 IC 위치를 고정했다. 시간 화살표의 길이는
물리 실행 시간에 비례하지 않는다.

세 분기는 대안이다. 한 시행에서는 통과한 IC 중 하나만 균일하게 선택한다.
흐린 IC는 미선택 위치이며, 반드시 실패했다는 뜻은 아니다. 선택된 IC의
상태와 기록은 유지하며, 패자 reset은 현재 이상적·0시간 모델이다.
모두 실패한 시행은 폐기한다.

전체 그림의 3단계 패치들은 ablation 전 grafted code다. 내부 그림은
3번째 접합을 연 후의 코드이며, 그 전에 두 면으로 3라운드 안정화한다.
확대도는 실제 체크의 데이터 지지영역을 그린다. 다각형의 변은 CNOT 간선이
아니다. 보조 큐비트와 게이트 순서는 생략했다. 색 있는 단일 점은 1체 체크다.

라운드 표기는 현재 코드의 실제 차이를 반영한다:
  corner: graft 3 + ablation 전환 1 + 후속 2.
  edge: 직접 graft 3 + ablation을 포함한 최종 측정 2.
  interior: 첫 graft 3 + 세 번째 접합 3 + ablation을 포함한 최종 측정 2.
코너 원본 함수는 r_end 외에 전환 라운드를 별도로 더한다. 새 직접 graft
함수에서는 final_rounds에 전환 라운드가 포함된다.

그림 생성 시, 공개 API로 만든 실제 회로의 growth/third_attachment 흐름과
최종 체크 집합이 그림에 사용한 집합과 정확히 일치하는지 확인했다.
검사: .collab/checks/20261125-154928-218220/pytest (5 passed, 24.52초).
이는 그림 데이터의 일치 검사이며 새 오류율 실험이 아니다. 과학 회로는 수정하지 않았다.

재현: ESCAPE_FIGURE_FONT=/path/to/NanumGothic-Regular.ttf ./collab.sh check pytest --target tests/test_escape_process_figure.py
폰트 원본: https://raw.githubusercontent.com/google/fonts/main/ofl/nanumgothic/NanumGothic-Regular.ttf
폰트 라이선스: https://raw.githubusercontent.com/google/fonts/main/ofl/nanumgothic/OFL.txt
생성기: code/tools/draw_multiplexed_escape_process.py
원시 체크 목록과 소스 지문: multiplexed_escape_figure_data.json
