# ARION 기술백서

ARION은 비행 로그와 PX4 MAVLink UDP 데이터를 사용자 컴퓨터에서 처리하는 드론 비행 분석 앱입니다. 이 문서는 앱을 수정·시험·재배포하고, 기존 모델과 기체별 파인튜닝 후보를 운영하는 개발자를 대상으로 합니다.

## 기능과 지원 범위

저장된 PX4 ULog와 ArduPilot BIN은 기체 프로파일과 비행 구간을 지정해 분석합니다. 실시간 AI는 PX4 MAVLink UDP를 사용합니다. 앱은 수신과 기록을 담당하며, 종료 뒤 저장된 원문에서 비행 후 판정을 생성합니다. 기본 모델은 4로터 입력을 사용합니다.

## 실행 구조와 데이터 흐름

```mermaid
flowchart LR
    Log[PX4 ULog 또는 ArduPilot BIN] --> Prepare[로그 검사와 구간 준비]
    PX4[PX4 MAVLink UDP] --> Capture[원문 기록과 10초 입력 버퍼]
    Prepare --> Model[로컬 CPU 모델]
    Capture --> Model
    Profile[기체 프로파일] --> Prepare
    Profile --> Model
    Model --> Result[실측과 예측 · 점수 · 판정 기준]
    Result --> View[React 화면과 로컬 결과 저장]
```

Electron 실행기는 루프백 주소의 임시 포트에서 FastAPI를 시작합니다. 화면과 로컬 API는 `UI/`에 있고, AI 작업 실행과 로그 전처리는 `ai/localflight/`에 있습니다. 모델·추론·적응 코드는 `ai/learning/flight_models/`에 있습니다.

기체 프로파일에는 비행제어기, 모터 출력 채널과 범위, 배터리 직렬 셀 수·용량, IMU·배터리·출력 인스턴스가 필요합니다. 전처리는 유효 신호와 기록 공백을 구분합니다. 실시간 분석은 100 ms 그리드에 정렬한 입력을 10초 지연으로 확정합니다. 필요한 신호가 부족하면 예측 또는 판정을 보류합니다.

## 모델과 판정

비행 중 LSTM·Transformer 4종은 팩 전압과 롤·피치·요 각속도를 예측합니다. 비행 후 4종은 사용 가능한 비행 기록을 바탕으로 전압 예측과 비행 단위 판정을 제공합니다. 이상 의심은 해당 모델의 판정 기준을 넘었다는 뜻입니다. 기본 모델과 보정 파일은 하나의 묶음으로 관리합니다.

기체별 파인튜닝에는 정상 학습 로그, 별도 정상 보정 로그, 독립 평가 로그가 필요합니다. 같은 원본 또는 같은 수집 날짜의 로그는 한 역할로 묶습니다. 출력층 적응과 보정 후 후보 모델과 전용 기준을 함께 선택할 수 있습니다. 초기 모델과 후보의 예측 오차, 경보 횟수와 분석 범위를 비교합니다.

## 빌드와 런타임

| 대상 | 빌드 기준 |
| --- | --- |
| 화면 | Node.js 22 계열에서 22.12 이상을 사용합니다. 재현 시험은 Node.js 22.23.5와 npm 10.9.9를 사용했습니다. Vite 7.3.7과 프런트엔드 의존성은 `UI/frontend/package-lock.json`을 따릅니다. |
| 패키징 | 호스트 Python 3.10, Electron 45.5.0, python-build-standalone CPython 3.10.21 릴리스 `20260929`. 고정 해시는 `ai/localflight/desktop_native.py`에 있습니다. |
| 배포 런타임 | Windows·Ubuntu PyTorch `2.1.2+cpu`, macOS PyTorch `2.1.2`. NumPy `1.26.4`, safetensors `0.4.5`, FastAPI `0.135.1`, Uvicorn `0.41.0`, pymavlink `2.4.50`, pyulog `1.1.0`. 전체 버전은 `ai/localflight/requirements-desktop-*.lock`을 따릅니다. |
| Ubuntu x64 | Ubuntu 24.04.5 x64와 `dpkg-deb`를 사용합니다. 설치본은 시스템 그래픽 라이브러리에 의존합니다. |
| Windows x64 | 기존 GitHub Actions 환경은 Windows Server 2025 x64이고 Inno Setup 6으로 EXE를 만듭니다. |
| macOS | 기존 GitHub Actions 환경은 macOS 15 Apple Silicon과 Intel입니다. 각 호스트에서 `codesign`, `ditto`, `hdiutil`을 사용해 `.dmg`를 만듭니다. |
| 브라우저 개발 서버 | Python 3.11 이상과 `UI/backend/requirements.lock.txt`를 사용합니다. 로컬 모델 작업은 별도 AI Python을 사용합니다. |

네이티브 빌드는 모델 8종의 가중치, 설정, 보정 기준, `manifest.json`, `SHA256SUMS`가 필요합니다. 설치 파일의 SHA-256과 소스 리비전을 배포 기록에 연결합니다. Windows 후보는 서명 전이며 macOS 후보는 ad-hoc 서명과 공증 전 상태입니다. [빌드 명령과 배포 절차](ai/DESKTOP_RELEASE.md)

## 검증 범위

X500 시뮬레이션 평가에는 정상 250런과 이상 200런을 사용했습니다. 비행 중 모델의 정상 경보는 24–30런이고 이상 탐지는 152–184런이었습니다. 비행 후 모델은 정상 경보 1–13런과 이상 탐지 193–200런을 기록했습니다. 정상 SITL 호버에서도 비행 후 Transformer 2종이 이상 의심을 표시한 사례가 있습니다. 실제 정상 ArduPilot BIN 분석과 일부 기체의 보정 사례가 있으며, 실기체 고장 탐지 성능은 확인된 고장 자료로 별도 검증합니다.

설치본의 기능 시험은 합성 ULog 350프레임을 모델 8종으로 분석하고, 그래프·UDP 원문 저장·종료를 확인합니다. [배포 검증 체크리스트](ai/RELEASE_CHECKLIST.md)

## 운영과 인수

앱 시작 문제가 있으면 데이터 폴더의 `desktop.log`에서 백엔드 기동과 모델 목록을 확인합니다. UDP 관측이 없으면 송신 대상 IP와 포트를 대조합니다. 관측이 있는데 결과가 비어 있으면 기체 프로파일, 시스템·컴포넌트·IMU ID와 필수 메시지 수신 상태를 확인합니다.

업데이트 전 앱을 닫고 데이터 폴더를 백업합니다. 기존 로그·프로파일·분석·후보를 새 설치본에서 열어 본 뒤 배포합니다. 기업 인수 시험에는 기업 계정에서 소스를 수정하고 대상 OS 설치본을 만들기, 샘플 분석과 UDP 원문 저장, 기존 사용자 데이터 열기와 복원을 포함합니다.
