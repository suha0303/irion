# ARION 데스크톱 설치본 빌드

대상 OS와 아키텍처에서 네이티브 빌드를 실행합니다. 지원 대상과 필요한 버전은 [기술백서](../TECHNICAL_WHITEPAPER.md#빌드와-런타임)에 있습니다.

## 빌드

1. 모델 묶음을 `release-inputs/models`에 준비합니다. 필요한 파일은 `manifest.json`, `SHA256SUMS`, 모델별 `fit/bundle.json`, `fit/model.safetensors`, `calibration/calibration.json`입니다.
2. `UI/frontend`에서 `npm ci --ignore-scripts`, `npm test`, `npm run build`를 실행합니다.
3. 저장소 루트에서 `PYTHONPATH`를 `ai`로 설정합니다. PowerShell에서는 `$env:PYTHONPATH = 'ai'`를 사용합니다.

```text
python -B -m localflight.desktop_native --model-source release-inputs/models --output build/installers
```

Ubuntu는 `.deb`, Windows는 `.exe`, macOS는 아키텍처별 `.dmg`를 생성합니다. 설치본과 `.sha256`을 함께 배포합니다. Python·Electron 바이너리는 빌드 시 다운로드하고 고정된 SHA-256과 대조합니다. 설치된 앱은 번들에 포함된 CPU 런타임을 사용합니다.

Windows 후보의 EXE는 코드 서명 전이며, macOS DMG는 개발용 ad-hoc 서명과 공증 전 상태입니다. 기존 [네이티브 후보 CI](../../.github/workflows/desktop-candidates.yml)는 검증한 모델 입력을 준비한 비공개 저장소에서 수동 실행합니다.

[배포 검증 체크리스트](RELEASE_CHECKLIST.md)를 적용합니다.
