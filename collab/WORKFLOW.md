# Claude Code · Codex 협업 워크플로

이 문서는 `collab/` 컨트롤러로 작업을 진행하는 방법을 설명합니다. 컨트롤러는
언어·프로젝트에 중립이며, 환경·검증 명령·한도는 모두 `collab.json`에서 읽습니다.
Claude가 계획·구현을, Codex가 두 단계를 독립적으로 검토하며, 결정적인
컨트롤러가 승인 게이트를 통과한 결과만 남깁니다.

## 역할

- **운영자(사용자/Codex 채팅)**: 작업을 의뢰하고, 컨트롤러가 올린 질문에 답하며,
  필요한 판단을 내립니다. 모든 질문과 결정은 이 Codex 채팅을 통해 오갑니다.
- **Codex(접수·검토자)**: 작업을 접수해 `./collab.sh run`으로 시작하고, 상태를
  모니터링하며, 계획·구현을 독립적으로 검토합니다. 실행 결과(worktree)를 확인한
  뒤에 사용자 요청 범위 안에서 통합을 진행합니다. Claude가 작성한 테스트와 문서도 검토합니다.
- **Claude(계획·구현자)**: 승인된 계획만 구현하고, 격리된 worktree 안에서만
  파일을 편집합니다. 검증은 설정된 체크로만 실행합니다.

## 시작 전 점검

```sh
./collab.sh doctor
```

설정, 정확한 Git 루트와 깨끗한 베이스라인, 필수 경로, 공유 의존성, 실행 파일
가용성을 점검합니다. 의존성 설치나 로그인, 커밋은 수행하지 않습니다.

## 작업 실행

```sh
./collab.sh run "<작업 설명>"          # 또는 --task-file <경로>
./collab.sh run --plan-only "<작업>"   # 계획 합의까지만
```

`run`은 worktree와 실행 제안을 만든 뒤 **첫 모델 호출 전에** 멈춥니다.
Codex 운영자는 역할별 모델 ID·effort, CLI 경로·버전, 시간·반복 한도,
보고 비용 상한을 사용자에게 보여 주고 실제 답변을 받습니다. 모델은 대신 선택하지 않습니다.
`--version` 조회는 모델 호출이 아닙니다. 지원 여부를 확인하지 못한 모델을 사용 가능하다고 표시하지 않습니다.

선택값은 실행별 JSON 파일로 준비합니다. `models`는 `claude`, `codex` 각각의
`model`, `effort`이고, `max_cost_usd`는 양수 또는 명시적인 `null`입니다.
현재 Codex CLI는 실제 모델 ID와 달러 비용을 보고하지 않으므로
`allow_unverified_codex_model`, `allow_unknown_cost` 두 제한을 설명하고 사용자가
수용한 경우에만 `true`로 기록합니다. 알 수 없는 비용을 0으로 처리하지 않습니다.

```sh
./collab.sh execution --settings-file /path/to/selected-execution.json
./collab.sh execution                  # 현재 확인 제안과 sha256 표시
./collab.sh resume --confirm-execution <사용자가 확인한 제안의 sha256>
```

이후 **Claude 계획 ⇄ Codex 검토 → 사용자 계획 승인 → Claude 구현** 순서로 진행합니다.
기본 `require_plan_approval`은 true입니다. 합의 후 Codex는 요구사항·검증 기준·
테스트 변경 목록·위험을 제시하고 사용자가 승인할 때만 `resume --implement`를 실행합니다.
설정에서 승인을 꺼도 연구 가정이나 기존 테스트를 바꾸는 계획은 사용자 승인이 필요합니다.
중요한 판단이 생기면 양측 모델의 `open_questions`를 그대로 전달하고 기다립니다.

- 이름 있는 Git 브랜치에서, 작업 트리가 깨끗한 상태로 실행하세요.
- 컨트롤러는 베이스 커밋에서 `collab/<run-id>` 브랜치의 격리된 worktree를
  만들고, 설정된 공유 의존성을 무시되는 심볼릭 링크로 연결합니다.
- 한도(`max_plan_rounds`, `max_code_rounds`, `call_timeout`, `test_timeout`,
  `wall_timeout`)의 기본값은 `collab.json`에서 오며, CLI 옵션으로 덮어쓸 수
  있습니다.
- 호출마다 확인된 모델·effort를 명시하고 CLI 실행 파일·버전을 대조합니다.
  호출 후 확인 가능한 실제 모델 ID가 다르면 결과를 채택하지 않습니다.
  호출을 시작한 뒤 모델 또는 CLI를 바꾸려면 새 작업을 만듭니다.
- 비용은 `usage.json`, `state.json`, `REPORT.md`에 기록합니다. 상한은 **보고된 비용**에
  적용하며 Claude에는 남은 상한을 전달합니다. Codex 미보고 비용을 포함하는 전체 청구액의
  절대 상한은 보장하지 않습니다. `wall_timeout`은 한 번의 실행/재개 시간 제한입니다.
- `idle_timeout`(기본 180초) 동안 stdout·stderr 증가가 없으면 종료합니다.
  변경이 없는 계획·검토 호출만 한 번 재시도하며 구현 호출은 자동 재시도하지 않습니다.

## 상태와 질문

```sh
./collab.sh status      # 현재 단계·상태·결과 커밋 요약(JSON)
./collab.sh report      # 사람이 읽는 REPORT.md 출력
./collab.sh questions   # 대기 중인 사용자 판단 항목(JSON)
./collab.sh stop        # 다음 모델 호출 전 안전하게 중단 요청
```

컨트롤러가 사용자 판단이 필요한 질문을 올리면 상태가 `awaiting_user`가 됩니다.
질문은 이 Codex 채팅에서 운영자에게 전달하고, 운영자의 실제 답변으로만
재개합니다. 모델의 추측으로 답을 대신하지 않습니다.

## 재개

```sh
./collab.sh resume --answer-file <답변파일>   # 대기 중 질문에 대한 실제 답변
./collab.sh resume --replan                   # 피드백으로 계획부터 재검토
./collab.sh resume --implement                # 계획 완료 상태에서 구현 진행
```

새로운 사용자 입력은 기존 승인(최종 단계 포함)을 무효화하고 계획 단계로
되돌립니다.

## 검증 체크

```sh
./collab.sh check                     # required_checks 전체 실행
./collab.sh check <id>                # 특정 체크 실행
./collab.sh check <id> --target <경로>  # 대상을 받는 체크 하나에 파일 지정
```

- 실행할 체크는 `collab.json`의 `checks`/`required_checks`에서 옵니다.
- `--target`은 대상을 받는 체크를 **정확히 하나** 명시적으로 선택했을 때만
  사용할 수 있습니다.
- Claude는 구현 중 설정된 `./collab.sh check <id>` 형태로만 검증을 실행합니다.
- 승인된 계획을 검증할 때 컨트롤러는 필수 체크를 항상 포함해 모든 체크를
  실행하며, 전부 통과해야만 통과로 기록합니다.
- `isolation: "copy"` 검사는 별도 복사본에서 실행합니다. 자동 검증의 복사본·측정값은
  해당 run의 `tests-*` 안에, 수동 `check`는 `.collab/checks/` 안에 남습니다.
  공유 의존성 이외의 심볼릭 링크는 거부합니다. 이는 파일 복제 방식이며 OS 보안 sandbox가 아닙니다.
- 연구 변경은 `research_change: true`와 `research_validation`을 계획에 명시합니다.
  각 기준에는 `check_id`, `metric`, `baseline_source`, `baseline_value`, `tolerance`
  (절대 오차), `shots`, `seed`가 필요합니다. 같은 검사 내 측정의 shots·seed는 동일해야 합니다.
  기준 출처·통계적 정당성은 Codex와 사용자가 검토하며 임의로 수치를 채우지 않습니다.
- 실험 어댑터는 `COLLAB_RESEARCH_CRITERIA`를 입력받고 `COLLAB_METRICS_FILE`에
  `{"metrics":{"metric_name":0.1},"shots":200000,"seed":0}` 형태를 기록합니다.
  측정 누락·shots/seed 불일치·허용 오차 초과는 실패입니다.
- MagicState의 `ic-smoke`는 dcolor=3, p=0.0005, unitary/Y IC 폐기율 검사입니다.
  수동 실행은 200,000 shots·seed 0의 **참고용 진단**이며 과학적 합격 판정이 아닙니다.
  이는 shared-qubit E2E 오류의 검증을 대신하지 않습니다.

## 연구 데이터와 테스트 보호

`protected_paths`는 단계 전후 원본·worktree의 해시를 확인하고 변경·추가·삭제 시 중단합니다.
검사가 잘못된 쓰기를 탐지해도 자동으로 파일을 복원하지는 않습니다. 보호 데이터 변경이
실제 task라면 사용자와 정확한 범위를 정해 설정 및 기준 커밋을 갱신하고 새 run을 시작합니다.

기존 `test_patterns` 일치 파일은 기본적으로 수정·삭제를 거부합니다. 정확한 파일과 이유를
계획의 `test_changes`에 명시하고 두 모델과 사용자가 승인해야 허용합니다. 새 테스트도 Codex가
검토합니다. 자동 테스트 선작성·기준 커밋 실패 확인·독립 테스트 작성자 단계는 아직 지원하지 않습니다.
내부 `locked_tests` 해시 검사만으로 그 전체 절차가 구현됐다고 간주하지 마세요.

`research_paths`에 해당하는 소스 변경은 수치 검증이 있는 연구 계획의 사용자 승인을 요구합니다.
연구 의미가 있는 다른 경로의 변경도 모델은 같은 원칙으로 선언해야 합니다.
리뷰 findings에는 위치와 근거를 넣습니다. 스타일은 minor로 구분하며, 근거가 부족한
심각한 지적은 증거를 요청하거나 사용자에게 질문합니다. 사실인 오류를 자동으로 낮추지 않습니다.

## 독립적인 결과와 통합

- 각 실행 결과는 원본 작업 폴더를 건드리지 않고 `collab/<run-id>` 브랜치와
  해당 worktree에만 남습니다.
- 단계별 JSON, 모델 응답, 검증 로그, `REPORT.md`는 `.collab/runs/<run-id>/`에
  보관됩니다.
- 운영자(Codex)가 변경 내용을 확인한 뒤에만 원본 브랜치로의 통합을 진행합니다.
  컨트롤러는 승인된 결과를 해당 결과 브랜치에 커밋하며, 원본 브랜치에 머지하거나 푸시하지 않습니다.

## 규칙

- Claude는 격리된 worktree 밖을 수정하지 않으며, 승인된 요구사항·컨트롤러·에이전트
  규칙·Git 히스토리·설정·검증 명령을 바꿔 승인을 강제하지 않습니다.
- 이 컨트롤러가 핸드오프/상태 기록(`HANDOFF.md`, `REPORT.md`)을 소유합니다.
  수동으로 편집하지 마세요.
- 컨트롤러나 다른 에이전트를 재귀적으로 실행하지 않습니다.
