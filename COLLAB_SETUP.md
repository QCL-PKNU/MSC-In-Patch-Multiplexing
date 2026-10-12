# Codex · Claude 협업 환경

2026-10-12, 공통 모듈 2.1.0을 `magicstate-v2` 프로필로 설치했다.
Claude가 정리한 연구 환경과 알려진 오류는 기존 `SETUP_NOTES.md`를 그대로 따른다.
프로젝트별 경로·검증·보호 규칙은 `collab.json`, 공통 절차는 `collab/WORKFLOW.md`에 있다.

사용자는 **이 프로젝트를 연 Codex에 task를 요청**하면 된다. Codex 운영자가 다음 절차를 관리한다.

1. 역할별 모델 ID·effort·CLI 버전·시간/보고 비용 한도를 제시하고 사용자 확인을 받는다.
2. Claude 계획과 Codex 검토를 반복한다. 양측 합의 후 계획·검증 기준·위험을 사용자에게 보여 준다.
3. 사용자 승인 후 Claude가 격리된 worktree에 구현한다.
4. 설정된 검증과 Codex 리뷰를 수행하고 Claude가 필요한 수정을 반복한다.
5. 중요한 판단은 사용자에게 질문한다. 결과와 양측 의견은 `.collab/runs/<ID>/REPORT.md`에 남는다.

모델 후보는 비워 두었다. 이번 설치에서는 유료 모델 호출을 새로 실행하지 않았다.
현재 Codex CLI의 실제 모델 ID와 USD 비용 미제공 제한을 실행 전 설명하고 확인받는다.
보고 비용 상한은 전체 청구액의 절대 상한이 아니다. 별도 VS Code Claude 대화는 이 실행기에 연결되지 않는다.
Codex 채팅이 열려 있는 동안 운영하며 앱이 닫혀도 알림을 보내는 상시 서비스는 아니다.

설치 검증: 공통 모듈 자동 검사 85개, 설치된 기본 pytest 4개 통과.
`ic-smoke` 실제 실행: 200,000 shots, seed 0, dcolor=3, p=0.0005,
IC 폐기율 0.154655 (30,931회). 복사본에서 측정한 참고용 값이며 과학적 합격 기준이나 E2E 검증이 아니다.
연구 코드 전체 471개 검사의 재실행 또는 알려진 연구 오류 수정은 이번 설치 범위에 포함하지 않았다.

가상환경 `code/.venv`와 로컬 Claude 설정은 유지한다. Git에는 가상환경·로컬 Claude 설정·캐시·
`.collab` 기록·worktree를 제외하고 프로젝트와 협업 설정의 기준 상태를 저장한다.
보호 데이터·기존 테스트 변경은 자동 감시한다. 자동 TDD 선작성/기준 실패 확인과 추가 Claude 검토자는 보류했다.

다른 프로젝트에도 `/root/document/codex-claude-collab/install.py <폴더> --profile <프로필>` 또는
`--config <설정 파일>`로 설치할 수 있다. 공통 실행기를 다시 작성할 필요가 없다.

반영/보류 이유: `/root/document/codex-handoff/2026-10-12_claude_collab_review.md`의 결정 기록.
검증 증거: `/root/document/codex-claude-collab/VALIDATION.md` 및 `validation/`.
