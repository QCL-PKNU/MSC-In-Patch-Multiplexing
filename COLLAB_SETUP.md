# Codex · Claude 협업 환경

2026-10-13, 공통 모듈을 **2.2.0으로 업그레이드했다**.
최초 설치는 2026-10-12의 2.1.0 / `magicstate-v2` 프로필이며, 기존 `collab.json`을 보존했다.
Claude가 정리한 연구 환경과 알려진 오류는 기존 `SETUP_NOTES.md`를 그대로 따른다.
프로젝트별 경로·검증·보호 규칙은 `collab.json`, 공통 절차는 `collab/WORKFLOW.md`에 있다.

사용자는 **이 프로젝트를 연 Codex에 task를 요청**하면 된다. Codex 운영자가 다음 절차를 관리한다.

1. 역할별 모델 ID·effort·CLI 버전·시간/보고 비용 한도를 제시하고 사용자 확인을 받는다.
2. Claude 계획과 Codex 검토를 반복한다. 양측 합의 후 계획·검증 기준·위험을 사용자에게 보여 준다.
3. 사용자 승인 후 Claude가 격리된 worktree에 구현한다.
4. 설정된 검증과 Codex 리뷰를 수행하고 Claude가 필요한 수정을 반복한다.
5. 중요한 판단은 사용자에게 질문한다. 결과와 양측 의견은 `.collab/runs/<ID>/REPORT.md`에 남는다.

2.2의 검토 자료 묶음(기본 100,000 bytes)과 같은 역할·단계의 세션 이어 쓰기가 활성화되어 있다.
작업 분류를 생략하면 `research`이며, `trivial`/`standard`도 계획·검토·사용자 승인을 모두 유지한다.
간단·일반 작업은 최대 2라운드, 연구 작업은 기존 최대 4라운드이며, 미합의 상태에서 한도에
도달하면 사용자에게 묻는다. Fast mode는 사용하지 않고 모델·effort와 필수 검사를 낮추지 않는다.

2026-10-13 사용자 요청에 따라 모델을 다음과 같이 명시적으로 고정했다.

| 역할 | 모델 ID | 추론 강도 |
|---|---|---|
| Claude 계획·구현 | `claude-fable-5-1` | Extra high (`xhigh`) |
| Codex 검토 | `gpt-6-astra` | Extra high (`xhigh`) |

Fable 5.1은 요청된 Claude 후보 중 성능 최상위이고, Astra는 Codex 목록에서 성능 최상위다.
목록 첫 번째인 GPT-6.1 Sol은 기본 추천 순서이며 성능 등급 순서가 아니므로 선택하지 않았다.
두 모델의 목록 노출과 `xhigh` 지원을 CLI의 비추론 메타데이터 조회로 확인했다.
이는 실제 추론 성공이나 과금 가능 여부의 검증은 아니다.

Fable 5.1의 공식 최소 버전은 Claude Code 2.1.257이다. 협업용 안정판 **2.1.287**을
`/root/document/.collab-tools/claude/2.1.287/claude`에 별도 설치하고 공식 SHA-256을 대조했다.
`collab.json`의 `agents.claude`가 이 실행 파일을 가리킨다. 전역 CLI 2.1.159는 교체하지 않았고,
협업 환경에는 `DISABLE_AUTOUPDATER=1`을 지정해 확인 중인 실행 파일이 자동 변경되지 않게 했다.
다른 컴퓨터로 옮길 때 이 경로의 CLI도 준비하거나 해당 컴퓨터의 실행 파일 경로를 지정해야 한다.
Codex CLI는 기존 **0.162.0-alpha.17.2**를 사용한다. 두 역할 모두 별칭·자동 모델 대체를 사용하지 않는다.

요청된 **실제 연동 시험 1회가 완료됐다**. 사용자가 보고 비용 5달러와 CLI의 미제공 정보 제한을
수용한 뒤, Fable 계획 → Codex 계획 승인 → 사용자 계획 승인 → Fable 구현 → 필수 검사 →
Codex 최종 승인 → 결과 커밋 저장까지 진행했다. 모델 호출은 총 4회이며 실행 상태는 `complete`다.
시험 결과는 별도 worktree의 `value.txt` 한 파일(정확히 `modular-ok` + LF, 11바이트)이다.
기존 시험 파일과 v2 연구 파일 338개를 보존했고 시험 결과 파일을 v2에 추가하지 않았다.
보고 비용 소계는 $1.403568이며 Codex 2회 호출의 비용은 미제공이다. 이는 전체 청구액이 아니다.
검토 묶음 전달·단계별 세션 분리·사용자 승인 대기를 실제로 확인했다. 각 단계에서 한 번에 합의해
동일 단계 세션 이어 쓰기와 피드백 수정 반복은 이번 실제 시험에서 발생하지 않았고 자동 검사로만 검증했다.
Codex의 일부 셸 조회는 환경의 bwrap 제한으로 실패했으며, 리뷰는 읽을 수 있는 파일·diff와
컨트롤러가 실제 실행한 필수 검사 로그를 대조했다. 모든 셸 도구가 동작한다는 보장은 아니다.
시험의 보고 비용 한도는 5달러이며, v2 프로젝트의 `max_cost_usd`는 기존 `null`을 보존했다.
최종 기록: [실제 시험 보고서](../codex-claude-collab/validation/optimization-live-run/REPORT.md),
[검증 요약](../codex-claude-collab/validation/optimization-live-run/SUMMARY.json).
현재 Codex CLI의 실제 모델 ID와 USD 비용 미제공 제한을 실행 전 설명하고 확인받는다.
보고 비용 상한은 전체 청구액의 절대 상한이 아니다. 별도 VS Code Claude 대화는 이 실행기에 연결되지 않는다.
Codex 채팅이 열려 있는 동안 운영하며 앱이 닫혀도 알림을 보내는 상시 서비스는 아니다.

2.2 업그레이드 검증: 공통 모듈 자동 검사 100개, 설치된 기본 pytest 4개 통과.
배포본·manifest 해시 일치, 재설치 미리보기 변경 없음, 최초 설치 전 원본 338개 파일의 해시·권한 유지.
기존 2.1 모듈의 복구 사본은 `../codex-claude-collab/validation/v2-module-before-2.2.tar.gz`에 있다.
자동 검사는 CLI 대역을 사용하므로 실제 모델 연동 성공이나 속도 개선 실측을 뜻하지 않는다.

이전 2.1 설치 때(2026-10-12)의 `ic-smoke` 실제 실행: 200,000 shots, seed 0, dcolor=3, p=0.0005,
IC 폐기율 0.154655 (30,931회). 복사본에서 측정한 참고용 값이며 과학적 합격 기준이나 E2E 검증이 아니다.
연구 코드 전체 471개 검사의 재실행 또는 알려진 연구 오류 수정은 이번 설치 범위에 포함하지 않았다.

가상환경 `code/.venv`와 로컬 Claude 설정은 유지한다. Git에는 가상환경·로컬 Claude 설정·캐시·
`.collab` 기록·worktree를 제외하고 프로젝트와 협업 설정의 기준 상태를 저장한다.
보호 데이터·기존 테스트 변경은 자동 감시한다. 자동 TDD 선작성/기준 실패 확인과 추가 Claude 검토자는 보류했다.

다른 프로젝트에도 `/root/document/codex-claude-collab/install.py <폴더> --profile <프로필>` 또는
`--config <설정 파일>`로 설치할 수 있다. 공통 실행기를 다시 작성할 필요가 없다.

반영/보류 이유: `/root/document/codex-handoff/2026-10-12_claude_collab_review.md`의 결정 기록.
검증 증거: `/root/document/codex-claude-collab/VALIDATION.md` 및 `validation/`.

모델 선정 근거: [Claude Fable 5.1](https://platform.claude.com/docs/en/models/fable-5-1/overview),
[Claude Code 모델·버전·effort](https://code.claude.com/docs/en/model-config),
[OpenAI 공식 GPT-6 Astra 설명](https://developers.openai.com/api/docs/models/gpt-6-astra).
