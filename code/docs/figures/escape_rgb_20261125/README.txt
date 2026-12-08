현재 구현된 변·내부 Escape의 ablation 전 RGB stabilizer 도식
재검토: review/README.txt와 review/same_renderer_comparison.png를 함께 확인할 것.
그림과 코드의 일치는 사용자가 요구한 연속적인 접합 기하구조의 완성을 뜻하지 않는다.
d1=3, 공통 목표 패치 크기 D=15, quarter_turns=0.
edge_interior_rgb_grafted: 두 선택 결과의 전체 패치.
edge_interior_rgb_detail: 변 / 내부 첫 접합 / 내부 세 번째 접합 후 확대.
edge_interior_rgb_separate_xz: 겹침을 제거하기 위해 X와 Z를 분리.
RGB는 실제 public circuit의 outgoing flow color flag에서 추출했다.
진한색 X, 연한색 Z. RGB flag가 없는 체크는 회색이다.
원본 RGB 팔레트는 tile_rgb_color를 따른다. 회색은 첨부 그림처럼 명도를 높였다.
모든 후보 stabilizer의 basis/support/color를 실제 회로와 대조했다.
점은 실제 데이터 및 측정 보조 큐비트이며, 중복 ancilla는 한 번만 그렸다.
면의 경계는 CNOT 연결선이 아니다. 두 ancilla 체크도 데이터 지지영역 하나로 그렸다.
서로 겹치는 면의 안쪽 축소는 원본 gen 도식의 표현 관례이며 물리 이동이 아니다.
X/Z 분리 도식에는 안쪽 축소를 적용하지 않았다. 작은 1/2-body 체크도 보존했다.
이 그림은 구현의 시각화이다. 새 회로 거리 또는 논리 오류율 검증이 아니다.
