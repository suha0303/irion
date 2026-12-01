import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import LocalLive from './LocalLive';
import { useLocalAI } from './useLocalAI';
import { CircleAlert, FileUp, Link2, Radio, Wind, X } from 'lucide-react';
import { ApiError, api, post, upload } from './api';
import { FlightBar, FlightPose, MonitorCharts, ObservationStrip } from './FlightMonitorViews';
import PlaybackDock from './PlaybackDock';
import { Diagnostics } from './Panels';
import type { Manifest, Point } from './types';
import type { Job } from './local-flight-types';
import { statusLabel } from './types';
import { useReplay } from './useReplay';
import { SourceDialog } from './SourceDialog';
import { useServerHealth } from './useServerHealth';
import { ArchivePanel } from './ArchivePanel';
import './extension.css';

const AircraftWorkspace = lazy(() => import('./AircraftWorkspace'));
const LogMonitor = lazy(() => import('./LogMonitor'));

type Tab = 'monitor' | 'log-monitor' | 'diagnostics' | 'local';
const titles = {
  monitor: ['실시간 비행 모니터링', 'MAVLink 연결 또는 저장된 수신 기록을 확인하세요.'],
  'log-monitor': ['로그 모니터링', '가져온 PX4 ULog와 ArduPilot BIN 기록을 확인하세요.'],
  local: [
    '로컬 AI · 기체 관리',
    '기체 정보부터 로그 준비, 분석과 파인튜닝까지 단계별로 진행하세요.',
  ],
  diagnostics: ['데이터 진단', '선택한 비행의 수신 주기, 누락과 입력 상태를 확인합니다.'],
};

export default function App() {
  const [runs, setRuns] = useState<Manifest[]>([]);
  const [runId, setRunId] = useState(() => {
    try {
      return localStorage.getItem('arion.selectedRunId') ?? '';
    } catch {
      return '';
    }
  });
  const [selectedTab, setTab] = useState<Tab>('monitor');
  const [points, setPoints] = useState<Point[]>([]);
  const [error, setError] = useState('');
  const [retryFile, setRetryFile] = useState<File | null>(null);
  const [uploadedLog, setUploadedLog] = useState<Job | null>(null);
  const [preparationLog, setPreparationLog] = useState<Job | null>(null);
  const [selectedLogId, setSelectedLogId] = useState('');
  const server = useServerHealth();
  const [busy, setBusy] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);
  const [batteryMetric, setBatteryMetric] = useState('battery_current_a');
  const [sourceModal, setSourceModal] = useState(false);
  const [localVisited, setLocalVisited] = useState(false);
  const openLocal = () => {
    setLocalVisited(true);
    setTab('local');
  };
  const fileInput = useRef<HTMLInputElement>(null);
  const run = runs.find((r) => r.run_id === runId);
  const availableRunId = run?.run_id ?? '';
  const local = useLocalAI(availableRunId);
  const tab = selectedTab;
  const viewingFlight = tab !== 'local' && tab !== 'log-monitor';
  const isLive = run?.source_kind === 'live';
  const { frame, playback, connection, command } = useReplay(availableRunId, isLive);
  useEffect(() => {
    if (runId) {
      try {
        localStorage.setItem('arion.selectedRunId', runId);
      } catch {
        /* Browser storage can be unavailable. */
      }
    }
  }, [runId]);
  const cursor = frame?.t_ms ?? 0;
  const connected = connection === 'connected';
  const reload = useCallback(async (preferred?: string) => {
    const data = await api<Manifest[]>('/runs');
    setRuns(data);
    setRunId(
      (previous) =>
        preferred ?? (data.some((r) => r.run_id === previous) ? previous : (data[0]?.run_id ?? '')),
    );
  }, []);
  useEffect(() => {
    if (server.status === 'offline') {
      setInitialLoading(false);
      return;
    }
    if (server.status !== 'online') return;
    let cancelled = false;
    reload()
      .catch((e) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setInitialLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [server.status, reload]);
  useEffect(() => {
    // A remembered selection may belong to a different local data directory.
    if (!availableRunId || !viewingFlight) return;
    let stale = false;
    setPoints([]);
    api<{ points: Point[] }>(`/runs/${availableRunId}/series`)
      .then((series) => {
        if (!stale) setPoints(series.points);
      })
      .catch((e) => {
        if (!stale) setError(e.message);
      });
    return () => {
      stale = true;
    };
  }, [availableRunId, isLive, viewingFlight]);

  useEffect(() => {
    if (frame?.live_series) setPoints(frame.live_series);
    if (frame?.manifest)
      setRuns((previous) =>
        previous.map((r) => (r.run_id === frame.run_id ? { ...r, ...frame.manifest! } : r)),
      );
  }, [frame?.live_series, frame?.manifest]);
  const sessionAction = async (action: string) => {
    setBusy(true);
    try {
      await post(`/sessions/${runId}/${action}`);
      await reload(runId);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  useEffect(() => {
    const keypress = (e: KeyboardEvent) => {
      if (
        e.code === 'Space' &&
        !['INPUT', 'BUTTON', 'SELECT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName) &&
        !sourceModal &&
        viewingFlight &&
        runId
      ) {
        e.preventDefault();
        command((isLive ? playback.following : playback.playing) ? 'pause' : 'play');
      }
      if (e.code === 'Escape' && sourceModal) {
        setSourceModal(false);
      }
    };
    document.addEventListener('keydown', keypress);
    return () => document.removeEventListener('keydown', keypress);
  });

  async function importLog(file?: File) {
    if (!file) return;
    setBusy(true);
    setError('');
    setRetryFile(null);
    try {
      const log = await upload<Job>('/local-ai/logs', file);
      setUploadedLog(log);
      setSelectedLogId(log.id);
      setTab('log-monitor');
    } catch (e) {
      setError((e as Error).message);
      if (e instanceof ApiError && e.kind === 'network') {
        setRetryFile(file);
        void server.check();
      }
    } finally {
      setBusy(false);
      if (fileInput.current) fileInput.current.value = '';
    }
  }
  return (
    <div className="app-shell balanced-workspace">
      <input
        ref={fileInput}
        type="file"
        accept=".ulg,.ULG,.bin,.BIN"
        className="visually-hidden"
        aria-label="PX4 ULog 또는 ArduPilot BIN 비행 로그"
        onChange={(e) => importLog(e.target.files?.[0])}
      />
      <div className="app-main">
        <header className="workspace-topbar">
          <a
            className="workspace-brand"
            href="#"
            onClick={(e) => {
              e.preventDefault();
              setTab('monitor');
            }}
            aria-label="ARION 실시간 비행 모니터링"
          >
            ARION<small>FLIGHT INSIGHTS</small>
          </a>
          <nav aria-label="주요 화면">
            {(['monitor', 'log-monitor', 'local', 'diagnostics'] as Tab[]).map((key) => (
              <button
                key={key}
                className={tab === key ? 'active' : ''}
                onClick={() => (key === 'local' ? openLocal() : setTab(key))}
                aria-current={tab === key ? 'page' : undefined}
              >
                {titles[key][0]}
              </button>
            ))}
          </nav>
          <span className={`server-indicator ${server.status}`} role="status">
            <i />
            {server.status === 'online'
              ? '로컬 API 연결됨'
              : server.status === 'offline'
                ? '서버 오프라인'
                : '연결 확인 중'}
          </span>
        </header>
        <main>
          <div className="page-heading">
            <div>
              <h1>{titles[tab][0]}</h1>
              <p>{titles[tab][1]}</p>
            </div>
            {(tab === 'monitor' || tab === 'log-monitor') && (
              <div className="heading-actions">
                {tab === 'monitor' && (
                  <button
                    className="button primary"
                    onClick={() => setSourceModal(true)}
                    disabled={server.status !== 'online' || busy}
                  >
                    <Radio size={17} />
                    실시간 연결
                  </button>
                )}
                {tab !== 'monitor' && (
                  <button
                    className="button primary"
                    onClick={() => fileInput.current?.click()}
                    disabled={server.status !== 'online' || busy}
                  >
                    <FileUp size={17} />
                    비행 로그 가져오기
                  </button>
                )}
              </div>
            )}
          </div>
          {server.status === 'offline' && (
            <section className="server-offline" role="alert">
              <Link2 size={19} />
              <div>
                <strong>대시보드 서버에 연결할 수 없습니다</strong>
                <p>
                  터미널에서 대시보드 폴더의 <code>./server.sh start</code>를 실행하세요. 화면과
                  업로드는 서버가 실행 중일 때 동작합니다.
                </p>
                <small>설치형 앱은 ARION을 닫은 뒤 다시 여세요.</small>
              </div>
              <button className="button small" onClick={() => server.check()}>
                연결 다시 확인
              </button>
            </section>
          )}
          {error && (
            <div className="notice error upload-notice" role="alert">
              <CircleAlert size={18} />
              <div>
                <strong>
                  {retryFile ? `${retryFile.name} · 가져오기 대기` : '요청을 완료하지 못했습니다'}
                </strong>
                <p>{error}</p>
              </div>
              {retryFile && (
                <button
                  className="button small"
                  onClick={() => importLog(retryFile)}
                  disabled={busy}
                >
                  가져오기 다시 시도
                </button>
              )}
              <button
                className="icon-button"
                aria-label="오류 메시지 닫기"
                onClick={() => {
                  setError('');
                  setRetryFile(null);
                }}
              >
                <X size={16} />
              </button>
            </div>
          )}
          {localVisited && (
            <div hidden={tab !== 'local'} className="local-management-page">
              <Suspense fallback={<div role="status">기체 관리 화면을 불러오는 중…</div>}>
                <AircraftWorkspace
                  active={tab === 'local' && server.status === 'online'}
                  uploadedLog={uploadedLog}
                  preparationLog={preparationLog}
                  chooseLog={() => fileInput.current?.click()}
                  uploading={busy}
                />
              </Suspense>
            </div>
          )}
          {tab === 'log-monitor' && server.status === 'online' && (
            <Suspense fallback={<div role="status">로그 모니터링을 불러오는 중…</div>}>
              <LogMonitor
                uploadedLog={uploadedLog}
                selectedId={selectedLogId}
                selectLog={setSelectedLogId}
                openInspection={(job) => {
                  setPreparationLog({ ...job });
                  openLocal();
                }}
              />
            </Suspense>
          )}
          {!viewingFlight ? null : !run ? (
            <div className="panel welcome">
              <div className="welcome-icon">
                <Wind size={40} />
              </div>
              <h2>
                {server.status === 'offline'
                  ? '서버 실행 후 비행 기록을 불러옵니다'
                  : initialLoading
                    ? '비행 기록을 불러오고 있습니다'
                    : '저장된 비행이 없습니다'}
              </h2>
              {server.status === 'online' && !initialLoading && (
                <p>실시간으로 연결하거나 PX4 .ulg 또는 ArduPilot .bin 로그를 가져오세요.</p>
              )}
            </div>
          ) : (
            <>
              <FlightBar
                icon={<Wind size={23} />}
                id="flight-select"
                label="비행 선택"
                value={runId}
                disabled={busy}
                onChange={setRunId}
                options={runs.map((item) => ({
                  id: item.run_id,
                  label: item.name,
                  keywords: item.source,
                }))}
                source={run.source}
                duration={run.duration_ms}
                observations={run.accepted_records}
                status={isLive ? '실시간 수신' : '기록 재생'}
              />
              {isLive && (
                <div className="session-toolbar">
                  <span>
                    <Radio size={16} />
                    {statusLabel[frame?.session?.state ?? run.session?.state ?? 'waiting'] ??
                      '수집 중'}{' '}
                    · 수집 {frame?.session?.last_sequence ?? 0}건
                  </span>
                  <code>{runId}</code>
                  <button
                    className="button small"
                    disabled={busy}
                    onClick={() => sessionAction('connect')}
                  >
                    입력 재연결
                  </button>
                  <button
                    className="button small"
                    disabled={busy}
                    onClick={() => sessionAction('finish')}
                  >
                    비행 종료 · 결과 분석
                  </button>
                  {frame?.session?.message && (
                    <p className="inline-error">{frame.session.message}</p>
                  )}
                </div>
              )}
              {connection === 'reconnecting' && server.status === 'online' && (
                <div className="notice error" role="alert">
                  <Link2 size={18} />
                  <div>
                    <strong>비행 데이터 스트림 연결이 끊겼습니다</strong>
                    <p>자동 재연결 중입니다. 마지막 시각을 보존하며 재생은 일시정지됩니다.</p>
                  </div>
                </div>
              )}
              {tab === 'monitor' && (
                <>
                  <ObservationStrip frame={frame} available={connected} />
                  {run.session?.kind === 'udp' && availableRunId.startsWith('live-') && (
                    <LocalLive
                      key={runId}
                      runId={runId}
                      live={!!isLive}
                      manage={openLocal}
                      state={local.state}
                      onState={local.setState}
                      recordedDurationMs={run.duration_ms}
                    />
                  )}
                  <ArchivePanel run={run} frame={frame} />
                  <FlightPose frame={frame} points={points} available={connected} />
                  <MonitorCharts
                    points={points}
                    cursor={cursor}
                    metric={batteryMetric}
                    onMetric={setBatteryMetric}
                  />
                </>
              )}
              {tab === 'diagnostics' && (
                <Diagnostics
                  run={run}
                  frame={connected ? frame : null}
                  metrics={null}
                  localAI={local.state}
                />
              )}
            </>
          )}
        </main>
        {run && viewingFlight && (
          <PlaybackDock
            isLive={isLive}
            cursor={cursor}
            duration={Math.max(run.duration_ms, cursor)}
            start={frame?.session?.buffer_start_ms ?? 0}
            playback={playback}
            command={command}
            available={connected}
          />
        )}
      </div>
      {sourceModal && (
        <SourceDialog
          close={() => setSourceModal(false)}
          created={(m) => {
            setRuns((previous) => [m, ...previous.filter((r) => r.run_id !== m.run_id)]);
            setRunId(m.run_id);
            setTab('monitor');
          }}
        />
      )}
    </div>
  );
}
