"""Own one local CPU live worker; telemetry transport remains passive."""

import asyncio
import json
import os
import re
import time
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from .buffered_chart import chart
from .local_flight import WHOLE_MODELS, read_job, write
from .streaming import SessionRun


class LocalLive:
    """Own live AI workers, recovery state and serialized end-of-flight
    actions.
    """

    def __init__(self, service, store):
        self.service, self.store = service, store
        self.workers = {}
        self.finish_locks = {}
        self.root = service.root / "live"
        self.root.mkdir(exist_ok=True)
        self.inflight_root = (
            str(service.inflight_root) if service.inflight_root else None
        )
        models = service.model_catalog()
        self.whole_run_root = (
            self.inflight_root
            if sum(model["task"] == "whole-run" for model in models)
            == len(WHOLE_MODELS)
            else None
        )
        for path in self.root.glob("*/state.json"):
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("status") not in ("finished", "error", "interrupted"):
                state.update(
                    status="interrupted",
                    prediction=None,
                    message="앱이 종료되었습니다. 저장된 기록을 확인하세요.",
                )
                write(path, state)

    def folder(self, run_id):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id):
            raise ValueError("Invalid session ID")
        if run_id not in self.store.catalog["sessions"]:
            raise KeyError(run_id)
        return self.root / run_id

    def state(self, run_id):
        path = self.folder(run_id) / "state.json"
        if not path.exists():
            run = self.store.get(run_id)
            available = (
                isinstance(run, SessionRun)
                and run.config.kind == "udp"
                and bool(self.inflight_root)
            )
            return dict(
                status="unconfigured",
                message="기체 프로파일과 로컬 모델을 연결하세요.",
                buffered_available=available,
                buffered_parallel=available,
            )
        state = json.loads(path.read_text(encoding="utf-8"))
        if (
            self.whole_run_root
            and state.get("mode") == "px4_buffered"
            and state["status"] == "finished"
        ):
            state["whole_available"] = (
                path.parent / "buffered-results.jsonl"
            ).is_file()
            summary = path.parent / "whole-summary.json"
            if "whole_summary" not in state and summary.is_file():
                state["whole_summary"] = json.loads(
                    summary.read_text(encoding="utf-8")
                )
        if (
            state.get("status") == "predicting"
            and time.time() - state.get("updated_at", 0) > 3
        ):
            return dict(
                state,
                status="stale",
                prediction=None,
                buffered_model_states=None,
                decision=dict(
                    status="unavailable", reason="CPU 작업 응답 지연"
                ),
                message="CPU 작업 응답 지연 · 이전 예측 숨김",
            )
        return state

    async def start(self, run_id, body):
        run = self.store.get(run_id)
        if (
            not isinstance(run, SessionRun)
            or not run.live
            or run.config.kind != "udp"
        ):
            raise ValueError("활성 PX4 MAVLink UDP 세션에서 시작해 주세요.")
        if not self.inflight_root:
            raise ValueError("비행 모델 경로를 확인하세요.")
        if self.service.active or self.workers:
            raise HTTPException(409, "다른 로컬 AI 작업이 실행 중입니다.")
        folder = self.folder(run_id)
        if folder.exists():
            raise ValueError(
                "이 세션의 AI 설정은 고정됩니다. 새 수집 세션에서 다시 연결하세요."
            )
        profiles = await self.service.call(
            dict(action="profiles", data_root=str(self.service.root))
        )
        p = next(
            (
                p["profile"]
                for p in profiles["profiles"]
                if p["version"] == body.get("profile_version")
            ),
            None,
        )
        if p is None:
            raise ValueError("등록된 기체 프로파일 버전을 선택해 주세요.")
        request = {
            key: body.get(key)
            for key in ("source_system", "source_component", "scope", "imu_id")
        }
        request.update(
            imu_message="HIGHRES_IMU",
            mode="px4_buffered",
            inflight_root=self.inflight_root,
            whole_run_root=self.whole_run_root,
            telemetry_policy=dict(
                schema="mavlink-acquisition/1",
                transport=run.config.kind,
                rates_hz={},
                automatic=False,
            ),
            profile=p,
            wire=str(run.wire_path),
            journal=str(run.path),
            output=str(folder),
            data_root=str(self.service.root),
        )
        if body.get("candidate_job"):
            choice = self.service.candidate_selection(body["candidate_job"])
            if not self.whole_run_root and not any(
                model.startswith("inflight-")
                for model in choice["candidate_models"]
            ):
                raise ValueError("이 세션에서 실행할 모델의 후보를 선택하세요.")
            request.update(choice)
        admitted = await self.service.call(
            dict(request, action="buffered_live_validate")
        )
        request["binding"] = admitted
        # Recheck after subprocess awaits: only one worker/job may acquire the
        # CPU.
        if self.service.active or self.workers:
            raise HTTPException(409, "다른 로컬 AI 작업이 실행 중입니다.")
        folder.mkdir()
        write(folder / "request.json", request)
        initial = dict(
            status="starting",
            message="로컬 CPU 모델 준비 중",
            mode="px4_buffered",
            forecast_models=list(admitted["models"]),
        )
        if request.get("candidate_job"):
            initial.update(
                candidate_job=request["candidate_job"],
                candidate_models=list(request["candidate_models"]),
            )
        write(folder / "state.json", initial)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            str(self.service.project / p)
            for p in ("ai", "ai/src", "Data/generation")
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.service.live_busy = True
        task = asyncio.create_task(self._worker(run_id, request, env))
        self.workers[run_id] = task
        return self.state(run_id)

    async def _worker(self, run_id, request, env):
        folder = self.folder(run_id)
        process = None
        try:
            with (folder / "worker.log").open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    str(self.service.python),
                    "-B",
                    "-m",
                    "learning.flight_models.app_live",
                    cwd=self.service.project,
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=log,
                    stderr=log,
                )
                process.stdin.write(json.dumps(request).encode() + b"\n")
                await process.stdin.drain()
                process.stdin.close()
                while process.returncode is None:
                    if (folder / "auto-finish.json").exists() and not (
                        folder / "finish"
                    ).exists():
                        await self.finalize(run_id)
                    try:
                        await asyncio.wait_for(process.wait(), 0.25)
                    except asyncio.TimeoutError:
                        pass
                if (
                    process.returncode
                    and self.state(run_id).get("status") != "error"
                ):
                    write(
                        folder / "state.json",
                        dict(
                            status="error",
                            message="로컬 AI 작업 종료 오류. worker.log 확인",
                        ),
                    )
        except asyncio.CancelledError:
            if self.state(run_id).get("status") not in ("finished", "error"):
                write(
                    folder / "state.json",
                    dict(
                        status="interrupted",
                        prediction=None,
                        message="앱 종료 · 원본 기록 보존",
                    ),
                )
            raise
        except Exception as error:
            write(
                folder / "state.json",
                dict(status="error", prediction=None, message=str(error)),
            )
        finally:
            if process and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            self.workers.pop(run_id, None)
            self.service.live_busy = False

    def finish(self, run_id):
        if run_id in self.workers:
            (self.folder(run_id) / "finish").touch()
        return self.state(run_id)

    async def finalize(self, run_id):
        # Stop the writer before freezing/hash-checking the journal. Manual and
        # automatic finish share this lock, so concurrent requests cannot race.
        lock = self.finish_locks.setdefault(run_id, asyncio.Lock())
        async with lock:
            run = self.store.get(run_id)
            if run_id in self.store.active:
                await self.store_sources.disconnect(run)
                run = await asyncio.to_thread(self.store.finish_session, run_id)
            self.finish(run_id)
            return run

    async def close(self):
        tasks = list(self.workers.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.workers.clear()
        self.service.live_busy = False


def attach(app, service, store):
    live = LocalLive(service, store)
    app.state.local_live = live
    live.store_sources = app.state.sources

    @app.get("/api/sessions/{run_id}/local-ai")
    def state(run_id: str):
        return JSONResponse(live.state(run_id))

    @app.post("/api/sessions/{run_id}/local-ai")
    async def start(run_id: str, body: dict):
        try:
            return await live.start(run_id, body)
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/sessions/{run_id}/local-ai/buffered-chart")
    def buffered_chart(
        run_id: str, model: str | None = None, comparison: str | None = None
    ):
        session = store.catalog["sessions"].get(run_id)
        folder = live.root / run_id
        if not session or not (folder / "request.json").is_file():
            raise HTTPException(404, "이 비행에 분석 그래프 기록이 없습니다.")
        workers = getattr(app.state, "buffered_chart_workers", {})
        try:
            if comparison:
                row = read_job(service.job_path(comparison))
                if (
                    row["action"] != "replay_candidate"
                    or row["status"] != "complete"
                    or row["request"]["run_id"] != run_id
                    or row["result"]["buffered_summary"]["wire_sha256"]
                    != session.get("sha")
                ):
                    raise ValueError("이 비행의 완료된 후보 분석을 선택하세요.")
                folder = Path(row["request"]["output"])
            return JSONResponse(
                chart(
                    folder,
                    model,
                    workers.get(run_id) if not comparison else None,
                    wire_sha=session.get("sha"),
                )
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (OSError, KeyError, TypeError) as error:
            raise HTTPException(
                422, "저장된 그래프 자료를 읽지 못했습니다."
            ) from error

    @app.get("/api/sessions/{run_id}/local-ai/candidate-replays")
    def candidate_replays(run_id: str):
        try:
            folder = live.folder(run_id)
            saved = json.loads(
                (folder / "request.json").read_text(encoding="utf-8")
            )
        except (OSError, KeyError, ValueError) as error:
            raise HTTPException(
                404, "이 비행의 저장된 분석 설정이 없습니다."
            ) from error
        rows = []
        for path in (service.root / "jobs").glob("*.json"):
            row = read_job(path)
            request = row["request"]
            if (
                row["action"] == "replay_candidate"
                and request.get("run_id") == run_id
            ):
                rows.append(
                    dict(
                        id=row["id"],
                        candidate_job=request["candidate_job"],
                        status=row["status"],
                        error=row.get("error"),
                        result=row.get("result"),
                        created_at=row["created_at"],
                    )
                )
        return JSONResponse(
            dict(
                profile_id=saved["profile"]["id"],
                scope=saved["scope"],
                recorded_candidate=saved.get("candidate_job"),
                replays=sorted(
                    rows, key=lambda row: row["created_at"], reverse=True
                ),
            )
        )

    @app.post("/api/sessions/{run_id}/local-ai/candidate-replays")
    async def candidate_replay(run_id: str, request: dict):
        state = live.state(run_id)
        if (
            not live.inflight_root
            or state.get("mode") != "px4_buffered"
            or state["status"] != "finished"
        ):
            raise HTTPException(422, "종료된 PX4 UDP 비행 기록을 선택하세요.")
        session = store.catalog["sessions"].get(run_id, {})
        if not session.get("sha"):
            raise HTTPException(422, "비행의 확정 UDP 원문이 필요합니다.")
        try:
            folder = live.folder(run_id)
            saved = json.loads(
                (folder / "request.json").read_text(encoding="utf-8")
            )
            choice = service.candidate_selection(request.get("candidate_job"))
            output = service.root / "candidate-replays" / uuid4().hex
            return service.create_job(
                {
                    **saved,
                    **choice,
                    "action": "replay_candidate",
                    "run_id": run_id,
                    "inflight_root": live.inflight_root,
                    "whole_run_root": live.whole_run_root,
                    "wire_sha256": session["sha"],
                    "output": str(output),
                }
            )
        except (KeyError, ValueError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/sessions/{run_id}/local-ai/replay-buffered")
    async def replay_buffered(run_id: str):
        state = live.state(run_id)
        if state.get("mode") != "px4_buffered" or state["status"] != "finished":
            raise HTTPException(422, "종료된 PX4 10초 버퍼 세션을 선택하세요.")
        if service.active or service.live_busy or run_id in live.workers:
            raise HTTPException(409, "다른 로컬 AI 작업이 실행 중입니다.")
        service.live_busy = True
        try:
            return await service.call(
                dict(
                    action="buffered_live_replay",
                    output=str(live.folder(run_id)),
                )
            )
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from error
        finally:
            service.live_busy = False

    @app.post("/api/sessions/{run_id}/local-ai/postflight")
    async def compute_postflight(run_id: str):
        state = live.state(run_id)
        if not state.get("whole_available"):
            raise HTTPException(422, "종료된 PX4 비행 기록을 선택하세요.")
        if state.get("whole_summary"):
            return state
        if service.active or service.live_busy:
            raise HTTPException(409, "다른 로컬 AI 작업이 실행 중입니다.")
        folder = live.folder(run_id)
        service.live_busy = True
        try:
            saved = json.loads(
                (folder / "request.json").read_text(encoding="utf-8")
            )
            await service.call(
                dict(
                    action="buffered_whole_score",
                    folder=str(folder),
                    whole_run_root=live.whole_run_root,
                    expected=saved["binding"].get("whole_models"),
                )
            )
            return live.state(run_id)
        except (ValueError, KeyError, OSError) as error:
            raise HTTPException(422, str(error)) from error
        finally:
            service.live_busy = False

    @app.post("/api/sessions/{run_id}/message-rates")
    async def configure_rates(run_id: str):
        try:
            request = json.loads(
                (live.folder(run_id) / "request.json").read_text(
                    encoding="utf-8"
                )
            )
            result = app.state.sources.rates.start(store.get(run_id), request)
            (live.folder(run_id) / "rate-error.json").unlink(missing_ok=True)
            return result
        except (ValueError, OSError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    return live
