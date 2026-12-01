import { useEffect, useState } from 'react';
import { Radio, X } from 'lucide-react';
import { api, post } from './api';
import type { InputProfile, Manifest } from './types';

export function SourceDialog({
  close,
  created,
}: {
  close: () => void;
  created: (m: Manifest) => void;
}) {
  const [kind, setKind] = useState('udp'),
    [profiles, setProfiles] = useState<InputProfile[]>([]),
    [profile, setProfile] = useState('mavlink_common_v1');
  const [host, setHost] = useState('127.0.0.1');
  const [name, setName] = useState('실시간 비행'),
    [port, setPort] = useState('14560'),
    [device, setDevice] = useState(''),
    [baud, setBaud] = useState('115200'),
    [source, setSource] = useState('');
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false);
  const compatible = profiles.filter(
    (item) => (item.input_format === 'normalized') === (kind === 'normalized'),
  );
  const selectedProfile = compatible.find((item) => item.profile_id === profile) ?? compatible[0];
  const portNumber = Number(port);
  const baudRate = Number(baud);
  const systemId = Number(source);
  const validLink =
    (kind !== 'udp' ||
      (host.trim() && Number.isInteger(portNumber) && portNumber >= 1024 && portNumber <= 65535)) &&
    (kind !== 'serial' ||
      (device.trim() && Number.isInteger(baudRate) && baudRate >= 1200 && baudRate <= 3000000)) &&
    (kind === 'normalized' ||
      !source.trim() ||
      (Number.isInteger(systemId) && systemId >= 1 && systemId <= 255));
  useEffect(() => {
    api<InputProfile[]>('/profiles')
      .then(setProfiles)
      .catch((e) => setError(e.message));
  }, []);
  const submit = async () => {
    if (!selectedProfile || !name.trim() || !validLink) return;
    setBusy(true);
    setError('');
    try {
      const m = await post<Manifest>('/sessions', {
        kind,
        name: name.trim(),
        profile_id: selectedProfile.profile_id,
        ...(kind === 'udp' && { host: host.trim(), port: portNumber }),
        ...(kind === 'serial' && { device: device.trim(), baud: baudRate }),
        source_system: kind !== 'normalized' && source.trim() ? systemId : null,
      });
      created(m);
      close();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="modal-backdrop" onClick={close}>
      <section
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="source-heading"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-heading">
          <h2 id="source-heading">실시간 입력 연결</h2>
          <button className="icon-button" aria-label="설정 닫기" onClick={close}>
            <X size={18} />
          </button>
        </div>
        <div className="inner">
          <label className="form-label">
            세션 이름
            <input
              className="text-input"
              value={name}
              maxLength={120}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <label className="form-label">
            입력 방식
            <select
              className="text-input"
              value={kind}
              onChange={(e) => {
                setKind(e.target.value);
                setProfile(
                  e.target.value === 'normalized' ? 'normalized_flight_v1' : 'mavlink_common_v1',
                );
              }}
            >
              <option value="udp">MAVLink UDP</option>
              <option value="serial">MAVLink 시리얼</option>
              <option value="normalized">공용 수집기 / 전처리 스트림</option>
            </select>
            <small>
              {kind === 'udp'
                ? 'PX4 MAVLink UDP에서 수신과 실시간 AI 분석을 사용할 수 있습니다.'
                : '이 방식은 수신·기록용입니다. 실시간 AI 분석은 PX4 MAVLink UDP에서 지원합니다.'}
            </small>
          </label>
          {compatible.length > 1 && (
            <label className="form-label">
              입력 데이터 계약
              <select
                className="text-input"
                value={selectedProfile?.profile_id ?? ''}
                onChange={(e) => setProfile(e.target.value)}
              >
                {compatible.map((item) => (
                  <option key={item.profile_id}>{item.profile_id}</option>
                ))}
              </select>
            </label>
          )}
          {kind === 'normalized' && (
            <div className="profile-summary">
              외부 전처리 입력 → 실시간 화면 + 60초 NPZ 저장
              <br />
              선택 프로필: {selectedProfile?.sample_period_ms ?? '—'}
              ms · {selectedProfile?.preprocess_version ?? '—'}
              <br />
              특징·단위·주기 변경은 새 프로필로 등록합니다. 학습은 외부에서 수행합니다.
            </div>
          )}
          {kind === 'udp' && (
            <>
              <label className="form-label">
                UDP 수신 주소
                <input
                  className="text-input"
                  value={host}
                  maxLength={64}
                  onChange={(e) => setHost(e.target.value)}
                />
                <small>같은 PC: 127.0.0.1 · 외부 기체 링크 수신: 이 PC의 LAN IP 또는 0.0.0.0</small>
              </label>
              <label className="form-label">
                전용 UDP 포트
                <input
                  className="text-input"
                  type="number"
                  min={1024}
                  max={65535}
                  value={port}
                  onChange={(e) => setPort(e.target.value)}
                />
              </label>
            </>
          )}
          {kind === 'serial' && (
            <>
              <label className="form-label">
                시리얼 장치
                <input
                  className="text-input"
                  placeholder="/dev/serial/by-id/… 또는 /dev/ttyACM0"
                  maxLength={256}
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                />
                <small>연결된 장치 경로를 입력하세요.</small>
              </label>
              <label className="form-label">
                Baud rate
                <input
                  className="text-input"
                  type="number"
                  min={1200}
                  max={3000000}
                  value={baud}
                  onChange={(e) => setBaud(e.target.value)}
                />
              </label>
            </>
          )}
          {kind !== 'normalized' && (
            <label className="form-label">
              MAVLink 시스템 ID · 선택
              <input
                className="text-input"
                type="number"
                min={1}
                max={255}
                value={source}
                onChange={(e) => setSource(e.target.value)}
              />
              <small>비워두면 첫 유효 기체를 사용합니다.</small>
            </label>
          )}
          {kind === 'serial' && <p>시리얼은 MAVLink 텔레메트리 수신에 사용합니다.</p>}
          {error && (
            <div className="notice error" role="alert">
              {error}
            </div>
          )}
          <div className="modal-actions">
            <button className="button" onClick={close}>
              닫기
            </button>
            <button
              className="button primary"
              disabled={busy || !selectedProfile || !name.trim() || !validLink}
              onClick={submit}
            >
              <Radio size={15} />
              수집 시작
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
