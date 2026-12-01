import type { LocalState } from './useLocalAI';
import { FlightVerdictCards } from './FlightAnalysisViews';

function label(id: string) {
  return id
    .replace('whole-run-', '')
    .replace('lstm-', 'LSTM · ')
    .replace('transformer-', 'Transformer · ')
    .replace('x', ' × ');
}

export function WholeRunCards({
  state,
  recordedDurationMs,
}: {
  state: LocalState;
  recordedDurationMs?: number;
}) {
  const summary = state.whole_summary;
  if (!summary) return <p>비행 종료 후 판정이 표시됩니다.</p>;
  return (
    <>
      <p>
        {recordedDurationMs != null && recordedDurationMs > 0
          ? `전체 수신 기록 ${(recordedDurationMs / 1000).toFixed(1)}초 · `
          : '전체 수신 범위 미확인 · '}
        판정 입력 {summary.duration_s.toFixed(1)}초 · 유효 프레임{' '}
        {summary.valid_frames.toLocaleString()} / {summary.frames.toLocaleString()}
      </p>
      <FlightVerdictCards
        items={summary.models.map((model) => ({
          key: model.model_id,
          model: label(model.model_id),
          candidate: Boolean(model.candidate_job),
          alarm: model.alarm,
          score: model.score,
          threshold: model.threshold,
          detail:
            model.score == null
              ? undefined
              : model.coverage == null
                ? undefined
                : `판정 입력 내 채점률 ${(model.coverage * 100).toFixed(1)}%`,
        }))}
      />
    </>
  );
}
