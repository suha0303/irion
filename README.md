# ARION · 드론 비행 분석

ARION은 저장된 PX4 ULog와 ArduPilot BIN, 그리고 PX4에서 보내는 MAVLink UDP를 분석하는 오프라인 데스크톱 앱입니다. CPU에서 비행 중 예측 모델 4종과 비행 후 판정 모델 4종을 실행합니다.

## 시작하기

| 하려는 일 | 안내 |
| --- | --- |
| 앱 설치와 첫 분석 | [설치본과 SHA-256](https://github.com/suha0303/irion/releases) · [첫 분석 실습](docs/TECHNICAL_WHITEPAPER.md#25-첫-분석-실습) · [기능별 사용 안내](docs/ai/USER_GUIDE.md) |
| 소스 실행과 설치본 빌드 | [개발 환경과 실행](UI/README.md) · [OS별 빌드 절차](docs/ai/DESKTOP_RELEASE.md). Git 클론에는 기본 모델 8종이 포함됩니다. |
| 기업 인수와 유지보수 | [기술백서](docs/TECHNICAL_WHITEPAPER.md) · [샘플·확장 실습·인수 시험표](docs/ai/enterprise/APPENDICES.md) |

## 주요 기능

| 기능 | 입력과 결과 |
| --- | --- |
| 로그 분석 | PX4 `.ulg`, ArduPilot `.bin` 파일을 불러와 기체 프로파일과 구간을 선택하고 실측·예측·이상 점수를 확인합니다. |
| 실시간 분석 | PX4 MAVLink UDP를 수신하고 원문을 저장합니다. 10초 입력 버퍼를 거쳐 비행 중 예측을 표시하고 기록을 마감하면 비행 후 판정을 계산합니다. |
| 기체별 파인튜닝 | 확인된 정상 학습·보정 로그와 독립 평가 로그로 출력층을 조정하고 후보와 전용 판정 기준을 저장합니다. |

## 저장소 구조

| 경로 | 역할 |
| --- | --- |
| `UI/frontend/` | 화면, 차트, 로그 재생 |
| `UI/backend/arion/` | 로컬 API, 입력 수신, 데이터 저장, AI 작업 관리 |
| `UI/desktop/` | Electron 실행기, 설치본 실행 시험 |
| `ai/localflight/` | 로그 검사, 기체 프로파일, 전처리, 모델 실행 연결, 패키징 |
| `ai/learning/flight_models/` | 비행 중·비행 후 모델, 학습, 추론, 기체별 적응 |
| `release-inputs/models/` | 설치본 빌드용 기본 모델 8종, 보정값, 체크섬 |
| `simulation/`, `Data/generation/` | PX4·Gazebo 시뮬레이션과 학습용 데이터 생성 |

시뮬레이션과 학습용 데이터 도구는 [수집·정제 안내](docs/data/PORTABLE_SETUP.md)를 참고하세요.
