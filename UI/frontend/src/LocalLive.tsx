import { lazy, Suspense, useState } from 'react';
import type { LocalState as State } from './useLocalAI';
import { localStatus as statusNames } from './local-insights';
import { api, post } from './api';
import type { Profile } from './local-flight-types';
import { numeric } from './types';
import { WholeRunCards } from './PostflightVerdicts';
import { FlightAnalysisPanel, FlightPostflight } from './FlightAnalysisViews';
import {
  CandidatePicker,
  CandidateReplayControls,
  type CandidateReplay,
} from './FlightModelCandidates';
import './local-flight.css';

const BufferedFlightChart = lazy(() => import('./BufferedFlightChart'));

type LiveProps = {
  runId: string;
  live: boolean;
  manage: () => void;
  state: State;
  onState: (state: State) => void;
  recordedDurationMs?: number;
};

export default function LocalLive({
  runId,
  live,
  manage,
  state,
  onState,
  recordedDurationMs,
}: LiveProps) {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [version, setVersion] = useState('');
  const [candidate, setCandidate] = useState('');
  const [comparison, setComparison] = useState<CandidateReplay | null>(null);
  const [system, setSystem] = useState(1),
    [component, setComponent] = useState(1);
  const [scope, setScope] = useState('real_aircraft');
  const [imuId, setImuId] = useState(0);
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false);
  const refresh = async () => {
    setProfiles(await api<Profile[]>('/local-ai/profiles'));
  };
  async function start() {
    setBusy(true);
    setError('');
    try {
      onState(
        await post<State>(`/sessions/${runId}/local-ai`, {
          profile_version: version,
          ...(candidate ? { candidate_job: candidate } : {}),
          source_system: system,
          source_component: component,
          scope,
          imu_id: imuId,
        }),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  const comparisonSummary = comparison?.result?.whole_summary;
  const shownState = comparison
    ? { ...state, whole_summary: comparisonSummary ?? undefined, whole_run_models: undefined }
    : state;
  const profileId = profiles.find((profile) => profile.version === version)?.profile.id;
  return (
    <FlightAnalysisPanel
      status={statusNames[state.status] ?? state.status}
      action={
        live && (
          <button className="button small" onClick={manage}>
            기체 프로파일 관리
          </button>
        )
      }
    >
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      {state.status !== 'unconfigured' && (
        <p>
          {(comparison?.candidate_job ?? state.candidate_job)
            ? `후보 ${(comparison?.candidate_job ?? state.candidate_job)?.slice(0, 8)} · 파인튜닝 모델 + 전용 보정 기준`
            : '원본 모델 · 기존 판정 기준'}
        </p>
      )}
      {Object.values(state.buffered_model_states ?? {}).some(
        (model) => model.scored_frames > 0,
      ) && (
        <p>
          {live ? '현재 경보' : '비행 중 경보'} ·{' '}
          {
            Object.values(state.buffered_model_states ?? {}).filter((model) =>
              live ? model.alarm : model.alarm_frames > 0,
            ).length
          }
          개 모델
        </p>
      )}
      {!live && state.status === 'finished' && state.mode === 'px4_buffered' && (
        <CandidateReplayControls runId={runId} choose={setComparison} selection={comparison?.id} />
      )}
      {live && state.status === 'unconfigured' && (
        <details
          onToggle={(e) => {
            if (e.currentTarget.open) void refresh().catch((e) => setError(String(e)));
          }}
        >
          <summary>이 비행의 모델 선택</summary>
          <div className="local-live-settings">
            <label className="form-label">
              기체 프로파일
              <select
                className="text-input"
                value={version}
                onChange={(e) => {
                  setVersion(e.target.value);
                  setCandidate('');
                }}
              >
                <option value="">등록된 버전 선택</option>
                {profiles.map((p) => (
                  <option
                    key={p.version}
                    value={p.version}
                    disabled={!p.eligibility.profile_complete}
                  >
                    {p.profile.name} · {p.version.slice(0, 8)}
                    {!p.eligibility.profile_complete ? ' · 정보 부족' : ''}
                  </option>
                ))}
              </select>
            </label>
            {profileId && (
              <CandidatePicker
                profile={profileId}
                scope={scope}
                value={candidate}
                onChange={setCandidate}
              />
            )}
            <label className="form-label">
              연결 대상
              <select
                className="text-input"
                value={scope}
                onChange={(e) => {
                  setScope(e.target.value);
                  setCandidate('');
                }}
              >
                <option value="real_aircraft">실기체</option>
                <option value="simulation_test">시뮬레이터 통신 시험</option>
              </select>
            </label>
            <label className="form-label">
              MAVLink system ID
              <input
                className="text-input"
                type="number"
                min={1}
                max={255}
                value={system}
                onChange={(e) => setSystem(Number(e.target.value))}
              />
            </label>
            <label className="form-label">
              component ID
              <input
                className="text-input"
                type="number"
                min={1}
                max={255}
                value={component}
                onChange={(e) => setComponent(Number(e.target.value))}
              />
            </label>
            <label className="form-label">
              MAVLink IMU ID · 로그 인스턴스와 별도
              <input
                className="text-input"
                type="number"
                min={0}
                max={255}
                value={imuId}
                onChange={(e) => setImuId(Number(e.target.value))}
              />
            </label>
          </div>
          <p>100ms 간격으로 확정한 프레임을 10초 지연으로 평가합니다.</p>
          <p>
            출력 port·배터리 ID·모터 채널과 출력 범위는 선택한 프로파일을 사용합니다. 필요한
            메시지가 없으면 예측을 보류합니다.
          </p>
          <button className="button primary" disabled={busy || !version} onClick={start}>
            {busy ? '연결 중…' : '비행 중 모델 4종 시작'}
          </button>
        </details>
      )}
      <p role="status">{state.message}</p>
      {state.scope && (
        <p>
          {state.scope === 'simulation_test' ? '시뮬레이터 통신 시험' : '실기체 입력'} · 비행 중
          모델 4종 · 10초 지연 판정
        </p>
      )}
      {state.prediction && (
        <>
          <p>
            관측 시작 후 {(state.prediction.origin_us / 1e6).toFixed(1)}초 기준 · 1초 뒤 모델값 ·
            10초 지연 표시
          </p>
          <div className="local-live-values">
            {['Roll 각속도', 'Pitch 각속도', 'Yaw 각속도', '팩 전압'].map((name, i) => (
              <div key={name}>
                <span>{name}</span>
                <strong>
                  {numeric(state.prediction!.values[i], i === 3 ? 2 : 3)}{' '}
                  <small>{state.prediction!.units[i]}</small>
                </strong>
              </div>
            ))}
          </div>
        </>
      )}
      {!!state.missing_features?.length && (
        <p>미수신·오래된 입력: {state.missing_features.join(', ')}</p>
      )}
      <FlightPostflight>
        {shownState.whole_summary ? (
          <WholeRunCards state={shownState} recordedDurationMs={recordedDurationMs} />
        ) : (
          <>
            {state.whole_status === 'running' && (
              <p role="status">비행 종료 후 모델을 계산하고 있습니다.</p>
            )}
            {state.whole_error && <p role="alert">{state.whole_error}</p>}
            {state.whole_available ? (
              <button
                className="button small"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  setError('');
                  try {
                    onState(await post<State>(`/sessions/${runId}/local-ai/postflight`));
                  } catch (failure) {
                    setError(String(failure));
                  } finally {
                    setBusy(false);
                  }
                }}
              >
                {busy ? '비행 후 판정 계산 중…' : '이 비행의 종료 후 판정 계산'}
              </button>
            ) : (
              state.whole_status !== 'running' && (
                <p>비행 종료 · 결과 분석을 누르면 전체 런 모델 4종의 판정이 표시됩니다.</p>
              )
            )}
          </>
        )}
      </FlightPostflight>
      {state.mode === 'px4_buffered' ? (
        <Suspense fallback={<p role="status">그래프 기능을 불러오는 중…</p>}>
          <BufferedFlightChart
            key={comparison?.id ?? runId}
            runId={runId}
            comparison={comparison?.id}
            live={!['finished', 'interrupted', 'error'].includes(state.status)}
          />
        </Suspense>
      ) : (
        <section className="buffered-chart">
          <h3>실측·예측·이상 점수 그래프</h3>
          <p role="status">모델 연결 후 그래프가 표시됩니다.</p>
        </section>
      )}
      <p className="muted">
        ‘비행 종료 · 결과 분석’은 수신 기록을 마치고 보존 구간을 분석합니다. 착륙·시동 해제 명령은
        전송하지 않습니다. 정상 범위·이상 의심은 보정된 잔차 기준이며 실기체 탐지 성능 검증과
        구분합니다.
      </p>
    </FlightAnalysisPanel>
  );
}
