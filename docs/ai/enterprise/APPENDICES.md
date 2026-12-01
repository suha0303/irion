# ARION 기술백서 별첨

[기술백서 본문](../../TECHNICAL_WHITEPAPER.md)에서 참조하는 인수 자료와 실습 절차입니다. 명령의 경로와 입력 파일은 받는 회사의 작업 위치에 맞게 설정합니다.

## A. 납품 목록과 체크섬

| 산출물 | 기준 또는 위치 | 인수 담당 |
| --- | --- | --- |
| 앱 소스 | `3a25d89ab7f4158a9d83c63b27270062d3247005` · [설치본 대응 커밋](https://github.com/suha0303/irion/commit/3a25d89ab7f4158a9d83c63b27270062d3247005) | 앱 개발 |
| 설치본·체크섬·플랫폼별 검증 JSON | [ARION v0.2.0-rc.4 프리릴리즈](https://github.com/suha0303/irion/releases/tag/v0.2.0-rc.4) | 배포 |
| 빌드용 기본 모델 8종 | Git 클론의 `release-inputs/models`에 포함된 가중치·스케일러·보정값, `manifest.json`, `SHA256SUMS`. | 모델 |
| 사용·개발·인수 자료 | [기술백서](../../TECHNICAL_WHITEPAPER.md), 이 별첨, [작성 점검표](WRITING_CHECKLIST.md), [사용 안내](../USER_GUIDE.md), [라이선스](../../../LICENSE) | 운영·개발 |
| 샘플·실습 | 별첨 C의 합성 ULog·프로파일, 별첨 E의 패치·도우미·검증 결과 | 개발·모델 |
| 실제 비행 자료·보정 후보·운영 백업 | 별도 인계 대상입니다. 권한, 데이터 식별값과 접근 위치를 별첨 F에 기록합니다. | 운영·모델 |

### 빌드용 모델 8종 인계 정보

| 확인 항목 | 인계 정보 |
| --- | --- |
| 실제 인계 위치 | [공개 GitHub의 기본 모델 묶음](https://github.com/suha0303/irion/tree/078786b19b6619f0ccb33aeabb62fcdf2c514945/release-inputs/models). 현재 `main`을 클론하면 `release-inputs/models`에 포함됩니다. |
| 접근 권한 부여 담당자(이름 또는 팀, 연락처) | 인계 시 확정 |
| 기업 계정의 접근 확인 상태 | 인계 시 확정 |

기업 개발자 계정으로 모델 묶음과 `manifest.json`, `SHA256SUMS`를 받을 수 있는지 확인한 뒤 접근 상태를 기록합니다.

| 설치본 | SHA-256 |
| --- | --- |
| `ARION-ubuntu-amd64.deb` | `7ab018ab717400a805cd0e7d2d3d4b123d5c1e5ecb0766d838e5c0ab24681b78` |
| `ARION-windows-x64.exe` | `ffb7e05546bc3ecd412052b6c5693fb499edbc260fb0824294525e94660df17a` |
| `ARION-macos-arm64.dmg` | `4ea2f6eb11fd485272ef8f42da32ae485001c17f616694e603e3ed58522288cd` |
| `ARION-macos-x64.dmg` | `0b2629833bcee1054da47ffc117fa60096afa28f029d828582269637592c4f4b` |

배포 파일과 이름 끝에 `.sha256`이 붙은 파일을 한 쌍으로 받아 대조합니다. 검증 JSON 이름은 `ARION-<플랫폼>-verification.json`이며 플랫폼 값은 `ubuntu-amd64`, `windows-x64`, `macos-arm64`, `macos-x64`입니다. 검증 JSON과 설치본 해시는 위 릴리즈에서, 플랫폼별 실행은 [공개 CI](https://github.com/suha0303/irion/actions/runs/46607332902)에서 확인합니다.

기준 빌드용 모델 투입물의 `manifest.json` SHA-256은 `92e9ae5501ed4e438c4e2f5645dd0a29d3a1c9a5d8d8fbc04004514dab77a548`, 체크섬 목록 `SHA256SUMS`의 SHA-256은 `d6d37be04465239e69df06a57bb94bfb6db7552374e36e028bb8ad5273691a7d`입니다. 받은 모델 묶음에서 이 값과 개별 파일 해시를 비교합니다.

## B. 데이터 필드와 설정 표

### B.1 common19 순서와 단위

| 위치(1부터) | 필드 | 단위·의미 |
| --- | --- | --- |
| 1–4 | `motor_request_front_right`, `motor_request_front_left`, `motor_request_rear_right`, `motor_request_rear_left` | 기체 프로파일에 따른 모터 요청값, 0–1 정규화 |
| 5–7 | `body_rate_p`, `body_rate_q`, `body_rate_r` | 몸체 p/q/r 각속도, rad/s |
| 8–10 | `body_rate_error_p`, `body_rate_error_q`, `body_rate_error_r` | 몸체 각속도와 명령 사이 오차, rad/s |
| 11–12 | `roll`, `pitch` | 자세, rad |
| 13–15 | `specific_force_x`, `specific_force_y`, `specific_force_z` | 몸체 축별 비력, m/s² |
| 16–17 | `climb_rate`, `climb_rate_error` | 상승률과 상승률 오차, m/s |
| 18–19 | `pack_voltage`, `pack_current` | 배터리 팩 전압 V, 전류 A |

공통 준비 배열 `run.npz`는 `values[T,19]`, `time_us[T]`(int64, 100,000µs 격자), `segment[T]`(int64, `-1`은 무효), `observed[T,4]`(bool, p/q/r, 전압)의 네 배열을 보존합니다. `values`는 float32 또는 float64이며 전압·전류는 공통 준비 자료에서 팩 단위입니다. 표시 그래프에서는 예측 대상에 맞춰 단위를 표기합니다. [입력 순서](../../../ai/src/capstone_ai/mapping.py) · [배열 검증](../../../ai/learning/flight_models/data.py)

### B.2 프로파일·실시간·실행 설정

| 필드 또는 설정 | 적용 규칙 |
| --- | --- |
| `schema`, `id`, `name`, `autopilot` | `drone.real-aircraft/1`, 식별·표시 이름과 PX4 또는 ArduPilot 구분. 저장 시 버전 식별값 생성. |
| `rotor_count`, `series_cells`, `capacity_ah` | 로터 수, 팩 직렬 셀 수, 정격 Ah. 이 릴리즈의 common19 앱 모델은 네 개 모터 입력을 사용합니다. |
| `motor_channels`, `output_min`, `output_max` | 방향별 1부터 시작하는 출력 채널, 원래 로그의 출력 단위·범위. |
| `imu_instance`, `battery_instance`, `actuator_instance` | 로그 신호 인스턴스. 누락이 허용되는 기록과 분석에 필요한 값은 프로파일 적격성 결과에서 구분합니다. |
| `firmware`, `battery_id`, `mapping_evidence`, `notes`, `provenance` | 확인 가능한 기체 구성과 기록 근거. |
| 수신 주소·포트, `source_system`, `source_component`, `imu_id` | PX4 MAVLink UDP 연결 및 신호 원천 식별. HIGHRES_IMU와 해당 기체 프로파일 필요. |
| `ARION_DATA_DIR`, `ARION_MODEL_ROOT` | 사용자 데이터 루트와 개발/빌드 검증용 모델 묶음 위치. 설치형 실행기는 번들 모델을 지정합니다. |
| `ARION_AI_ROOT`, `ARION_AI_PYTHON`, `ARION_PORT` | 소스 개발의 AI 프로젝트·추론 인터프리터·UI 포트. 기본값은 6.2절과 9장을 참조합니다. |

[기체 프로파일 검증](../../../ai/localflight/profiles.py) · [실시간 설정 결합](../../../UI/backend/arion/local_live.py)

### B.3 저장 결과를 따라가는 식별 정보

| 확인 항목 | 키·식별값 |
| --- | --- |
| 저장 카탈로그 | `catalog.json`의 `schema_version`, 세션과 원본·기록 경로. |
| 분석 작업 | 작업 `id`, `action`, `status`, `request`, `result` 또는 `error`; 완료 분석의 `flight_analysis`, 모델 ID와 구간 번호. |
| 실시간 기록 | `run_id`, UDP 원본 저장 방식 `udp-wire/1`, 원본 SHA-256, 전처리 리비전과 모델 결합 정보. |
| 모델 또는 후보 | 모델 ID와 가중치·번들·보정 SHA-256. 후보 선택에는 후보 작업 ID와 적용된 기체 프로파일 버전을 사용합니다. |
| 이관 | `.migrations/<작업 ID>/report.json`의 파일 인벤토리, 변경한 메타데이터, 원본 및 불변 자료 보존 확인. |

운영 기록에 앱 릴리즈·설치본 SHA-256과 원본 해시를 추가하면 설치 세대가 바뀐 뒤에도 같은 분석을 추적할 수 있습니다.

## C. 샘플 데이터와 기대 결과

| 샘플 | 용도·SHA-256 |
| --- | --- |
| [release-smoke.ulg](fixtures/release-smoke.ulg) | 합성 PX4 ULog. `538991a6ca4d365a4130565a1cddf5f99cf2eb132253a9a447c91652729e2dae` |
| [release-smoke-profile.json](fixtures/release-smoke-profile.json) | 샘플 프로파일의 값. `1d386075892783e9a6de8cddcb00d8a50fc680901fd62c9f8d8302fa72ce3377` |
| 승인된 ArduPilot BIN과 프로파일 | 회사의 BIN 운용 검수에 사용하며, 자료 위치와 원본 해시는 별첨 F에 기록합니다. |
| 합성 MAVLink | [설치본 검증 스크립트](../../../UI/desktop/release_check.py)가 루프백에서 원문을 만들어 매 시험에 사용합니다. |

| 시험 | 기대 결과 |
| --- | --- |
| ULog 가져오기·준비 | PX4로 읽히고, 샘플 프로파일과 3–38초 구간에서 분석 구간을 저장할 수 있습니다. |
| 기본 설치본 오프라인 | 모델 8개 결과, 보존 350프레임, 그래프 표시·재조회, 모델별 유효 채점이 생깁니다. 채점 수는 보존 수와 구분합니다. |
| 최소 UDP 수신·마감 | 송신 원문이 저장되고 원본 해시가 맞습니다. 입력이 부족한 최소 수신 시험에서는 종료 후 유효 프레임 0과 판정 불가를 확인합니다. |
| BIN 운용 검수 | ArduPilot로 읽히고 로그에 맞는 프로파일에서 유효 구간과 그래프를 확인합니다. 기대 채점 수와 허용 공백은 회사의 시험 로그에 맞게 기록합니다. |
| 잘못된 입력·교체 | 형식 오류 또는 채점 불가 이유가 나타납니다. 원본 샘플과 올바른 프로파일을 다시 사용해 정상 동작을 확인합니다. |

합성 파일을 새로 생성하는 로직은 `release_check.py`의 `write_ulog`입니다. 합성 샘플에서 확인한 결과는 기능 인수 기준으로 사용합니다.

## D. 빌드·배포 명령 모음

### D.1 Ubuntu에서 앱 개발과 회귀 시험

저장소 루트에서 실행합니다. `release-inputs/models`는 Git 클론에 포함된 기본 모델 8종 묶음입니다. 설치 또는 시험 전에 9.2절의 Python과 Node 버전을 확인합니다.

```bash
node --version
npm --version
python3 --version
python3.10 --version
(cd release-inputs/models && sha256sum -c SHA256SUMS)

python3.10 -m venv ai/.venv
ai/.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -r ai/requirements.lock "pymavlink==2.4.50"

./UI/setup.sh
./UI/test.sh

PYTHONPATH=ai:ai/src:Data/generation ai/.venv/bin/python -m pytest -q \
  ai/tests/test_flight_models.py \
  ai/tests/test_flight_model_adaptation.py \
  ai/tests/test_localflight_distribution.py \
  ai/tests/test_pretrain_source_lock.py

ARION_DATA_DIR="$PWD/build/development-data" \
ARION_MODEL_ROOT="$PWD/release-inputs/models" \
./UI/start.sh
```

브라우저에서 `http://127.0.0.1:8765`를 열고 사용 후 터미널의 개발 서버를 종료합니다. 기존에 준비된 호환 AI 인터프리터를 사용할 때는 개발 실행 줄에 `ARION_AI_PYTHON`의 절대 경로를 지정합니다. 개발·빌드 의존성은 각 가상환경 또는 빌드 러너에 설치합니다.

수집·전처리 회귀 시험은 별도 Python 3.12 가상환경으로 실행합니다. 아래 시험은 자료 수집을 시작하지 않습니다.

```bash
python3.12 -m venv Data/generation/.venv
Data/generation/.venv/bin/python -m pip install -r Data/generation/requirements-test.lock
PYTHONPATH=Data/generation:ai Data/generation/.venv/bin/python -m pytest -q \
  Data/generation/tests/test_mavlink_prepare.py
```

### D.2 네이티브 설치본 생성

Ubuntu 및 macOS에서는 해당 아키텍처의 호스트와 저장소 루트에서 실행합니다. Windows는 Python 3.10, Node 22와 Inno Setup 6이 준비된 PowerShell에서 실행합니다.

```bash
(cd UI/frontend && npm ci --ignore-scripts && npm test && npm run build)
PYTHONPATH=ai python3.10 -B -m localflight.desktop_native \
  --model-source release-inputs/models --output build/installers
```

```powershell
Push-Location UI/frontend
npm ci --ignore-scripts
npm test
npm run build
Pop-Location
$env:PYTHONPATH = 'ai'
python -B -m localflight.desktop_native --model-source release-inputs/models --output build/installers
```

빌더는 고정된 외부 Electron·Python 바이너리와 CPU 의존성을 준비합니다. 종료 코드와 산출물 SHA-256을 확인한 후 각 대상에서 설치합니다. [플랫폼별 빌드 및 시험 단계](../../../.github/workflows/desktop-candidates.yml) · [데스크톱 설치본 빌드](../DESKTOP_RELEASE.md)

### D.3 Ubuntu 설치본 기능 확인

아래 재현은 Linux 격리 실행을 지원하는 회사 시험 머신에서 별도 데이터와 디렉터리를 생성합니다. `unshare`, `ip`로 루프백만 올릴 수 있는 환경에서 실행합니다. 패키지 설치 단계의 시스템 의존성과 인터넷 차단 단계의 시험은 별도로 수행합니다.

```bash
(cd build/installers && sha256sum -c ARION-ubuntu-amd64.deb.sha256)
dpkg-deb -x build/installers/ARION-ubuntu-amd64.deb build/unpacked
core="$PWD/build/unpacked/opt/arion/resources/arion-core"
ARION_DATA_DIR="$PWD/build/gui-smoke-data" \
  "$PWD/build/unpacked/opt/arion/arion" --release-smoke
unshare --user --map-root-user --net -- sh -c 'ip link set lo up && exec "$@"' sh \
  env PYTHONHOME="$core/runtime" "$core/runtime/bin/python3.10" -s -B \
  UI/desktop/release_check.py --core "$core" --output "$PWD/build/offline-smoke"
```

`--output`은 매 실행마다 새 폴더를 지정합니다. `release-check.json`에서 모델 수, 350프레임, UDP 원본, 외부 연결 실패, 백엔드 종료 코드 0을 확인합니다. Windows와 macOS의 설치·차단·검증 명령은 위 후보 워크플로의 해당 OS 단계에서 확인합니다.

### D.4 사용자 데이터 이관

앱을 닫고 **실제 데이터 루트와 그 루트 밖의 새 대상**을 절대 경로로 지정합니다. Python 3.11 이상의 개발 환경에서도 실행할 수 있습니다. `--source`는 백업에 사용할 전체 데이터 루트입니다.

```bash
PYTHONPATH=UI/backend UI/.venv/bin/python -B -m arion.data_transfer \
  --source "$ARION_DATA_SOURCE" --destination "$ARION_DATA_DESTINATION"
```

출력의 `status`, `source_unchanged`, `report`를 확인합니다. 이후 `ARION_DATA_DIR="$ARION_DATA_DESTINATION"`으로 시험 앱을 열고 이전 자료를 재조회합니다. 본문 10장의 복구 기준을 적용합니다.

## E. 모델 추가 실습과 신규 기능 추가 실습

두 실습은 기존 코드에 적용하는 독립 패치입니다. 저장소 루트에서 `DOCROOT`에는 이 별첨과 `examples`가 있는 폴더, `MODEL_SOURCE`에는 Git 클론의 `release-inputs/models` 폴더, `AI_PYTHON`에는 별첨 D.1에서 준비한 Python 3.10 AI 인터프리터를 각각 절대 경로로 지정합니다. 각 실습 디렉터리에 새로운 데이터·설치본을 생성합니다.

### E.1 비행 중 LSTM 모델 추가

**변경 범위.** 기존 common19 입출력과 LSTM 구조를 유지하면서 비행 중 모델 `inflight-lstm-32x2`를 추가합니다. 파라미터·측정값은 합성 통합 시험용입니다. `models.py` 등록, 백엔드 카탈로그, 실시간 시작 버튼 수량, Electron과 설치본 검증 수량, AI 시험이 바뀝니다. 종료 후 모델 4개는 기존 구성으로 시험합니다.

**실행 절차.** 아래는 Bash의 예입니다. 대상 경로 이름에 이미 작업 사본이 있으면 새 이름을 사용합니다.

```bash
base=3a25d89ab7f4158a9d83c63b27270062d3247005
git worktree add --detach ../arion-model-lab "$base"
cd ../arion-model-lab
git apply --check "$DOCROOT/examples/add-inflight-model.patch"
git apply "$DOCROOT/examples/add-inflight-model.patch"

PYTHONPATH=ai:ai/src:Data/generation "$AI_PYTHON" \
  "$DOCROOT/examples/prepare-exercise-model.py" \
  --source "$MODEL_SOURCE" --output "$PWD/build/exercise-models"

(cd UI/frontend && npm ci --ignore-scripts && npm test && npm run build)
PYTHONPATH=ai:ai/src:Data/generation "$AI_PYTHON" -m pytest -q ai/tests/test_flight_models.py
PYTHONPATH=ai python3.10 -B -m localflight.desktop_native \
  --model-source build/exercise-models --output build/installers
```

별첨 D.3으로 Ubuntu 설치형 앱과 기본 기능을 확인합니다. 모델 선택에서 새 ID와 전체 9개, 비행 중 시작 화면에서 5개, 종료 후 모델 4개를 확인합니다. 준비한 합성 로그를 전체 모델과 신규 모델 단독으로 분석할 수 있습니다. 설치본 추출 후 같은 루프백 전용 환경에서 다음 명령으로 전체 합성 비행을 확인합니다.

```bash
core="$PWD/build/unpacked/opt/arion/resources/arion-core"
unshare --user --map-root-user --net -- sh -c 'ip link set lo up && exec "$@"' sh \
  env PYTHONHOME="$core/runtime" PYTHONPATH="$PWD/UI/desktop" \
  "$core/runtime/bin/python3.10" -s -B "$DOCROOT/examples/verify-exercise-live.py" \
  --core "$core" --output "$PWD/build/extended-smoke"
```

**기대 결과.** 9개 모델이 합성 ULog의 유효 구간을 처리하고 350프레임을 보존합니다. 합성 MAVLink에서는 5개 비행 중 모델 모두 채점 프레임이 있고 종료 후 모델 4개가 판정합니다. Ubuntu 확인값은 비행 중 각각 160프레임, 종료 후 유효 260프레임입니다. 시험용 복사본의 매니페스트 해시를 바꾸자 모델 묶음을 패키징 전에 거절했습니다. 현장 성능 평가는 7.4절의 승인 기준으로 진행합니다. [모델 패치](examples/add-inflight-model.patch) · [합성 자산 준비기](examples/prepare-exercise-model.py) · [합성 MAVLink 재현](examples/verify-exercise-live.py) · [검증 JSON](examples/model-verification.json)

### E.2 오프라인 그래프의 CSV 내려받기

**변경 범위.** 기존 저장 그래프의 현재 모델·구간·신호·판정 기준을 이용해 CSV를 내려받습니다. 저장 형식과 서버 요청은 기존 연결을 사용합니다.

```bash
base=3a25d89ab7f4158a9d83c63b27270062d3247005
git worktree add --detach ../arion-csv-lab "$base"
cd ../arion-csv-lab
git apply --check "$DOCROOT/examples/add-offline-csv.patch"
git apply "$DOCROOT/examples/add-offline-csv.patch"
(cd UI/frontend && npm ci --ignore-scripts && npm test && npm run build)
PYTHONPATH=ai python3.10 -B -m localflight.desktop_native \
  --model-source "$MODEL_SOURCE" --output build/installers
```

생성된 앱의 **로그 모니터링**에서 별첨 C의 로그를 분석합니다. 저장한 분석의 모델 `inflight-lstm-64x2`, 구간 1, 팩 전압, 원본 기준을 선택합니다. **현재 분석 구간 CSV 내려받기**를 눌러 파일을 열고 다음을 검증합니다.

| 항목 | 기대값 |
| --- | --- |
| 헤더 | `model_id,segment,time_us,signal,unit,rule,measured,predicted` |
| 데이터 | 데이터 350행, 시간 처음 `3000000`, 마지막 `37900000`, 간격 `100000`µs |
| 선택 일치 | `inflight-lstm-64x2,1`, `pack_voltage,V,original`. 신호나 모델을 전환한 다음 내려받으면 새 선택이 반영됩니다. |
| 포맷 | UTF-8 BOM, CRLF, 초기 미예측값은 빈 칸, 실측 0은 수치 0으로 기록 |
| 회귀 | 원본 결과를 다시 열 수 있고 설치본 확인에서 기본 모델 8개, 합성 ULog 350프레임, UDP 원본과 정상 종료를 확인합니다. |

Vitest 22개, Ubuntu 설치본 시험, 실제 설치형 앱의 CSV 내려받기를 확인했습니다. 기준판의 저장 결과를 이관해 연 뒤 Transformer 64x2와 롤 각속도(rad/s)로 바꿔 내려받은 파일도 데이터 350행과 새 선택을 확인했습니다. [기능 패치](examples/add-offline-csv.patch) · [다운로드 검증 JSON](examples/csv-verification.json)

## F. 인수 시험 체크리스트

| 인수 기록 | 기입란 |
| --- | --- |
| 회사·부서, 시험 일자와 장소 | |
| 앱 버전·소스 커밋, 설치본 SHA-256 | |
| 시험 OS·CPU, Python·Node·런타임 버전 | |
| 모델 묶음 해시, 기체·프로파일 버전 | |
| 사용 샘플·실비행 로그 식별값과 승인 위치 | |
| 결과·빌드 로그·스크린샷·이관 보고서 보관 위치 | |
| 운영·개발·모델·배포 책임자 | |

해당 항목을 실행한 후 체크합니다. 각 번호의 작업 기록에 실행자·시각·환경·통과/실패·증거를 남깁니다. 회사 적용 범위 밖의 항목은 이유와 승인자를 기록합니다.

### F.1 설치·운영

- [ ] **I-01** 회사 계정으로 소스, 설치본, SHA-256, 빌드용 기본 모델 8종에 접근할 수 있습니다.
- [ ] **I-02** 사용 대상 OS마다 설치본 무결성, 서명 상태, 설치·시작·정상 종료를 확인했습니다.
- [ ] **I-03** 합성 ULog와 프로파일을 등록하고 8종·350프레임, 그래프와 저장 작업 재조회를 확인했습니다.
  - 확인할 증거는 모델 8종 결과, 보존 350프레임, 실측·예측 그래프가 표시된 화면과 다시 열어 확인한 분석 작업 ID입니다. [샘플·기대 결과](#c-샘플-데이터와-기대-결과)
- [ ] **I-04** 실제 운용할 입력에서 승인된 자료로 분석하고 예상 구간·단위를 확인했습니다. BIN 사용 시 승인된 BIN과 프로파일을 기록했습니다.
- [ ] **I-05** PX4 실시간을 운용할 환경에서 원문 수신, 마감, UDP 원본·해시, 저장 결과 재조회를 확인했습니다.
- [ ] **I-06** 파인튜닝을 활용할 경우 역할이 분리된 적절한 자료로 후보를 만들고 전용 판정 기준과 함께 재적용했습니다.

### F.2 확장과 빌드

- [ ] **M-01** 별첨 E.1에서 새 모델 ID와 기존 8종, 비행 중 5종과 종료 후 4종을 확인했습니다.
- [ ] **M-02** 오프라인 그래프, 합성 MAVLink 채점, 해시 불일치 거절을 확인했습니다.
  - 확인할 증거는 모델 9종 분석과 신규 모델의 합성 MAVLink 채점이 기록된 검증 JSON, 해시 불일치 거절 로그입니다. [모델 실습의 검증 JSON](examples/model-verification.json)
- [ ] **M-03** 실제 모델 교체 시 독립 평가 기준, 자원 목표, 승인자와 이전 모델 복귀 방법을 기록했습니다.
- [ ] **S-01** 별첨 E.2를 새 작업 사본에서 적용하고 시험·빌드·설치했습니다.
- [ ] **S-02** 이전 결과를 열어 CSV의 현재 선택, 350행, 시간·단위·빈 값과 기존 기능을 확인했습니다.
  - 확인할 증거는 앱에서 내려받은 CSV 파일입니다. 헤더를 제외한 350행, 선택한 모델·신호·단위, 시간 간격과 미예측 빈 칸을 확인합니다. [CSV 검증 예시](examples/csv-verification.json)
- [ ] **S-03** 회사 담당자가 지원 대상에 맞는 빌드 환경과 모델 자산으로 새 배포 파일과 체크섬을 만들었습니다.

### F.3 업데이트·복구·인수 승인

- [ ] **R-01** 앱을 종료하고 설치본·모델 묶음·데이터 전체 백업의 위치와 해시를 기록했습니다.
- [ ] **R-02** 시험 사본을 이관해 새 앱에서 기존 로그·프로파일·분석 결과·후보·UDP 원본을 다시 열었습니다. 이관 보고서를 보존했습니다.
- [ ] **R-03** 이전 설치본과 호환 백업을 복구해 재실행·대표 분석·종료를 검증했습니다.
  - 확인할 증거는 사용한 이전 설치본과 호환 백업의 식별값, 이전 앱에서 대표 분석을 다시 연 화면 또는 작업 ID, 정상 종료를 기록한 복구 시험 기록입니다. [이전 버전 복구 절차](../../TECHNICAL_WHITEPAPER.md#104-이전-버전으로-복구)
- [ ] **R-04** 실기체 고장 탐지의 적용 범위와 독립 평가 결과 또는 검증 예정 조건을 기록했습니다.
- [ ] **R-05** 배포·서명·공증 판단과 남은 제한을 반영해 운영 및 유지보수 인수를 승인했습니다.

| 미완료 항목 번호 | 현재 상태·원인 | 담당자 | 완료 조건·기한 | 증거 |
| --- | --- | --- | --- | --- |
| | | | | |
| | | | | |

| 승인 역할 | 이름·서명 | 승인 일시와 조건 |
| --- | --- | --- |
| 기업 운영 담당 | | |
| 기업 유지보수 담당 | | |
| 기업 모델 담당 | | |
| 기업 배포 담당 | | |
