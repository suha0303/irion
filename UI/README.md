# ARION 앱 개발

## 실행

앱 화면을 소스에서 개발할 때는 저장소 루트에서 실행합니다. Git 클론에 포함된 `release-inputs/models`에는 기본 모델 8종과 `manifest.json`, `SHA256SUMS`가 들어 있습니다.

```bash
./UI/setup.sh
ARION_MODEL_ROOT="$PWD/release-inputs/models" ./UI/start.sh
```

브라우저에서 `http://127.0.0.1:8765`를 엽니다. 로컬 AI 작업은 `ai/.venv/bin/python`을 기본으로 사용합니다. 준비된 AI 인터프리터를 지정할 때는 `ARION_AI_PYTHON`을 사용합니다. 사용자 데이터를 분리할 때는 `ARION_DATA_DIR`를 설정합니다.

## 디렉터리와 진입점

| 기능 | 경로 |
| --- | --- |
| 화면과 화면 전환 | `frontend/src/App.tsx`, `frontend/src/AircraftWorkspace.tsx` |
| 로그 분석과 실시간 분석 | `frontend/src/LogAnalysis.tsx`, `frontend/src/LocalLive.tsx` |
| 로컬 HTTP·WebSocket API | `backend/arion/main.py` |
| 데이터 저장과 분석 작업 | `backend/arion/session_store.py`, `backend/arion/local_flight.py`, `backend/arion/local_live.py` |
| 데스크톱 시작과 종료 | `desktop/main.cjs`, `backend/arion/desktop.py` |
| 설치본 기능 확인 | `desktop/release_check.py` |

## 빌드와 시험

[데스크톱 배포 절차](../docs/ai/DESKTOP_RELEASE.md)의 명령을 사용합니다. 도구와 런타임 버전은 [기술백서](../docs/TECHNICAL_WHITEPAPER.md#빌드와-런타임)에 있습니다. API의 입력 계약과 스키마는 `UI/docs/`를 참고하세요.
