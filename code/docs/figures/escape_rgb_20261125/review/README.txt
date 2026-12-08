2026-11-25 사용자 지적에 따른 RGB 그림 재검토

동일한 그리기 코드, d1=3, D=15, ablation 전 상태로 원본 코너와 현재 변·내부를 비교했다.
same_renderer_comparison.png/.pdf/.svg에 결과를 저장했다.
각 *_native.svg는 matplotlib 변환을 거치지 않고 gen.Patch.write_svg로 직접 생성했다.

확인된 차이
- 원본 코너는 1큐비트 체크가 0개이며, 코너 접합 밖의 체크보드가 연속적이다.
- 현재 변은 1큐비트 체크 20개를 포함한다. 그림의 큰 흰 영역은 실제 체크 구성에 있다.
- 현재 내부의 세 번째 접합 후에는 1큐비트 체크가 0개이지만,
  주변 surface 체크가 제거·대체된 불규칙한 영역이 남아 있다.
- 모든 물리 사이트가 전체 그림 표시 범위 안에 있다. 잘려 나간 큐비트 때문에 생긴 차이가 아니다.
- 원래 공통 surface-code의 224개 체크 중 직접 측정 체크로 유지되지 않는 수는
  원본 코너 10, 현재 변 37, 현재 내부 50이다.
  이 중 현재 stabilizer 곱으로도 표현되지 않는 수는 각각 10, 31, 45이다.
  정상적인 코너 graft 자체도 surface 체크를 바꾸므로, 이 숫자만으로 오류나 성능을 판정하지 않는다.

소스 원인
_anchored_graft.py의 make_anchored_graft_candidate는 seam_extent='to_boundaries'에서
IC 주변부터 공통 외곽까지 이어지는 띠 영역의 surface 체크를 dropped로 분류한다.
_direct_graft_halo_recipes.json은 변·내부에 이 설정을 사용한다.
protect_reference_bulk는 조건에 맞는 inward bulk 체크 일부를 복원한다.
이후 frozen recipe가 선택한 작은 체크 등으로 남은 부분을 완성한다.
세 번째 내부 접합도 이 기반을 사용한다.

해석 정정
이전 그림의 supports/RGB 대조 통과는 그림과 현재 코드의 일치만 입증한다.
첨부된 원본 코너 그림과 같은 방식의 연속적인 기하구조를 변·내부까지 완성했다는
근거로 사용할 수 없다. 현재 구현의 접합부 설계와 검증 범위를 다시 구분해야 한다.
이번 확인만으로 기존 상태 전달·회로 실행·디코딩 검사를 무효화하거나
정확한 회로 거리를 판정하지 않는다. 과학 회로와 기존 검증 데이터는 변경하지 않았다.

검증: .collab/checks/20261125-161032-570632/pytest (공통 4개 + 신규 1개, 5 passed)
원시 구성·기저별 stabilizer span 검사: geometry_review.json
