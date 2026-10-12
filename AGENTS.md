<!-- BEGIN collab -->
## Claude Code · Codex 협업 모듈

이 프로젝트는 `collab/` 기반 협업 컨트롤러를 사용합니다. 역할과 절차는
[collab/WORKFLOW.md](collab/WORKFLOW.md)를 따르세요.

- 작업 시작·상태 확인은 `./collab.sh` 런처로 수행합니다.
- 첫 모델 호출 전 역할별 모델 ID·effort·CLI 버전·시간/비용 한도를 사용자에게 보여 주고 실제 확인을 받습니다.
- 두 모델이 합의한 계획은 사용자 승인 후 구현합니다. 중요한 판단·연구 기준·범위 변경도 질문하고 기다립니다.
- 검증은 설정된 체크를 통해 `./collab.sh check <id>`로만 실행합니다.
- 호출된 Claude와 검토용 Codex는 격리된 worktree 안에서만 작업합니다.
- 접수 담당 Codex는 진행 상황·질문·의견을 사용자에게 전달하고 결과 통합을 관리합니다.
<!-- END collab -->
