# MSC In-Patch Multiplexing

Magic-state cultivation의 IC 배치와, IC 위치를 유지한 직접 Escape를 연구하는 코드 및 검증 기록입니다. 기존 cultivation 구현을 바탕으로 확장했으며 원본 설명과 라이선스는 [code/README.md](code/README.md), [code/LICENSE](code/LICENSE)에 보존되어 있습니다.

**2026-12-08 현재: IC 141곳 검증, IC → 직접 Escape 39곳 검증, 나머지 102곳 미완료입니다.** 전체 위치의 직접 Escape가 완료된 구현이 아닙니다. 실험 중인 후보와 실패한 결과도 재현과 후속 연구를 위해 포함합니다.

| IC 거리 d | 최종 패치 D | IC 검증 | 직접 Escape 검증 | 직접 Escape 미완료 |
|---|---:|---:|---:|---:|
| 3 | 15 | 21 | 8 | 13 |
| 3 | 19 | 33 | 6 | 27 |
| 3 | 23 | 49 | 12 | 37 |
| 5 | 15 | 9 | 4 | 5 |
| 5 | 19 | 12 | 5 | 7 |
| 5 | 23 | 17 | 4 | 13 |
| 합계 | | 141 | 39 | 102 |

![d3/d5, D15/19/23의 IC 및 직접 Escape 검증 위치](code/docs/ic_escape_validation_map_20261208/validation_map_all.png)

초록색은 IC와 직접 Escape 검증 범위, 파란색은 IC만 검증된 위치입니다. 번호는 0부터 시작합니다. [위치별 CSV](code/docs/ic_escape_validation_map_20261208/sites.csv), [확대 가능한 PDF](code/docs/ic_escape_validation_map_20261208/validation_map_all.pdf), [그림의 근거](code/docs/ic_escape_validation_map_20261208/manifest.json)를 함께 제공합니다.

여기서 직접 Escape는 IC를 이동하지 않고 첫 graft부터 고정된 최종 D 영역에 연결하는 경로입니다. 작은 패치에서 Escape한 뒤 확장하거나 상태를 이동한 결과는 이 집계에 포함하지 않습니다. 저장된 상태 보존·단일 오류·승자 분기 검증 범위이며, 전체 물리 회로 거리 D를 증명한 결과는 아닙니다.

## 현재 연구 상태

- [최신 결과와 사용자 제약](code/docs/ic_direct_escape_existing_structure_20261208/REPORT_KO.txt), [기계 판독용 상태](code/docs/ic_direct_escape_existing_structure_20261208/STATUS.json)
- [기존 직접 Escape 검증 계약](code/docs/ic_inplace_direct_escape_20261208/contract.json), [위치별 근거 경로](code/docs/ic_inplace_direct_escape_20261208/direct_only_routes.json)
- [최신 후보의 실제 체크 로그](code/docs/ic_direct_escape_existing_structure_20261208/check_evidence/manifest.json)

현재 허용 범위는 **기존 측정 구조 안에서의 수정**입니다. 데이터 결합 후 cat 검증 측정을 추가하는 과거 제안은 채택되지 않았고 구현하지 않았습니다. 이전 날짜의 `complete` 이름이나 제안 문서는 당시 범위의 기록이며, 위 최신 상태를 대체하지 않습니다.

최신 대표 3개 위치의 경로·게이트 순서·준비 보호 위치 수정에서도 새로 수용한 회로는 0개입니다. 실제 회로 단일 오류 감사 9개 모두 실패했고, 다른 회피 경로 1개 및 nearby-cat 배치 3개는 생성에 실패했습니다. 수용 기준은 `misdecoded == undetected == opposite_observable_collisions == 0`으로 유지합니다. 준비 단계의 이상적 진단이나 정적 거리 증명만으로 물리 회로를 수용하지 않습니다.

## 실행과 검증

Linux에서 Python 가상환경을 준비합니다. 기존 환경에 관한 상세 설명은 [SETUP_NOTES.md](SETUP_NOTES.md), 버전 기록은 [code/requirements-lock.txt](code/requirements-lock.txt)를 참고하세요. [연구용 의존성](code/requirements-research.txt)은 배치 연구에서 사용한 PySCIPOpt 6.3.0을 추가합니다.

```bash
python3 -m venv code/.venv
code/.venv/bin/python -m pip install -r code/requirements-research.txt
./collab.sh check pytest --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_restores_all_borrowed_qubits
```

위 명령은 기본 회귀 검사와 bridge의 이상적 연산 일치를 확인합니다. 저장된 실행에서 5개 검사가 통과했으며, [로그](publication/checks/20261208-180048-075279/pytest/stdout.log)를 보존했습니다. 이는 전체 Escape 수용 검사가 아닙니다.

연구 후보의 물리 검사는 다음처럼 실행합니다. 이 후보는 현재 수용 기준을 만족하지 않으므로 실패가 예상됩니다. 실행 시간과 메모리 사용량이 크고, 실행 시 해당 결과 파일을 다시 기록합니다.

```bash
./collab.sh check pytest-outer-diagnostic --target tests/test_ic_direct_escape_existing_bridge_order_20261208.py::test_reverse_bridge_physical
```

`tests/`에는 성공한 회귀 검사와 미해결 후보를 기각하는 연구 검사가 함께 있습니다. 전체 테스트를 실행했을 때 모두 통과하는 상태라고 주장하지 않습니다. 검증은 기존 `collab.sh check`로 수행하며, 모델 협업 실행은 시작하지 않습니다.

## 저장소 구성과 재현 기록

- `code/src/`: 회로 생성, 검증, 디코딩 구현
- `tests/`: 연구 검사 및 결과 생성 코드
- `code/docs/`: 날짜별 결과, 위치 그림, 감사 보고서와 당시 소스 스냅샷
- `circuits/`, `stats.csv`, `code/assets/`: 기존 회로와 통계 자료
- `code/.outer_snapshots/`, `code/.outer_locks/`: 외부 패치 연구의 소스 스냅샷 및 증거 기록. 이름에 `locks`가 있어도 검증에 필요한 자료가 포함됩니다.
- `publication/source_manifest.json`: 업로드 준비 당시 연구 작업트리 파일들의 SHA-256, 기준 커밋, 이식한 링크 목록

기존 연구 이력과 증거 파일을 보존했습니다. 가상환경, 일반 Python 캐시, 로컬 모델 실행 대화 기록과 별도 다운로드 논문 PDF는 포함하지 않습니다. 소스 스냅샷의 3종 디렉터리 링크는 다른 checkout에서도 열리도록 상대 경로로 바꾸었으며, 해시 대상 소스 바이트는 유지했습니다. 과거 로그의 절대 경로는 당시 실행 위치를 기록한 값입니다. 일부 과거 연구 스크립트에도 로컬 임시 경로가 남아 있으므로, 전체 연구 기록을 새 환경에서 재실행하려면 해당 경로와 선택 의존성을 조정해야 합니다.
