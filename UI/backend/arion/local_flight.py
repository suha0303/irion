"""Local worker bridge. The UI interpreter never imports PyTorch."""

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from datetime import date
from pathlib import Path

from fastapi import File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

WHOLE_MODELS = [
    (f"whole-run-{kind}-{size}", f"{label} · {size.replace('x', ' × ')}")
    for kind, label in (("lstm", "LSTM"), ("transformer", "Transformer"))
    for size in ("64x2", "128x4")
]
FLIGHT_MODELS = [
    (model.replace("whole-run-", "inflight-"), label)
    for model, label in WHOLE_MODELS
]
TRAINING_ROLES = ("adaptation", "calibration", "evaluation")
CANDIDATE_ACTIONS = {"adapt_models", "import_candidate"}
ANALYSIS_JOB_ACTIONS = {
    "inspect",
    "timeline",
    "prepare",
    "admit_live",
    "analyze_logs",
    "replay_candidate",
} | CANDIDATE_ACTIONS
WORKER_ACTIONS = ANALYSIS_JOB_ACTIONS | {
    "profiles",
    "save_profile",
    "whole_live_validate",
    "buffered_live_validate",
    "buffered_live_replay",
    "buffered_whole_score",
    "log_monitor",
}


def read_job(path):
    """Open stored work records using the current public field names."""
    row = json.loads(path.read_text(encoding="utf-8"))
    saved_actions = {
        "v02_analyze": "analyze_logs",
        "v02_adapt": "adapt_models",
        "v02_candidate_import": "import_candidate",
        "v02_candidate_replay": "replay_candidate",
    }
    action = saved_actions.get(row.get("action"))
    if action:
        row["action"] = action
        if row.get("request", {}).get("action"):
            row["request"]["action"] = action
    result = row.get("result")
    if result and "v02" in result:
        result["flight_analysis"] = result.pop("v02")
    return row


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


class LocalFlight:
    """Run local CPU analysis jobs in the isolated AI environment, one at a
    time.
    """

    def __init__(self, root=None):
        candidates = (
            [Path(os.environ["ARION_AI_ROOT"])]
            if os.environ.get("ARION_AI_ROOT")
            else list(Path(__file__).resolve().parents)
        )
        self.project = next(
            (p for p in candidates if (p / "ai/localflight/cli.py").is_file()),
            None,
        )
        self.root = (
            Path(root)
            if root
            else (
                self.project / "ai/.local/desktop"
                if self.project
                else Path.home() / ".local/share/arion/local-ai"
            )
        )
        self.python = (
            Path(os.environ["ARION_AI_PYTHON"])
            if os.environ.get("ARION_AI_PYTHON")
            else self.project / "ai/.venv/bin/python"
            if self.project
            else None
        )
        self.active = None
        self.live_busy = False
        model_root = os.getenv("ARION_MODEL_ROOT")
        self.inflight_root = Path(model_root).resolve() if model_root else None
        self.process = None
        self.task = None
        self.root.mkdir(parents=True, exist_ok=True)
        for p in (self.root / "jobs").glob("*.json"):
            row = read_job(p)
            if row["status"] in {"queued", "running"}:
                row.update(
                    status="interrupted",
                    error="프로그램이 종료되었습니다. 자동 재실행하지 않습니다.",
                )
                write(p, row)

    def available(self):
        return self.python is not None and self.python.is_file()

    async def call(self, request, *, job=False):
        if request["action"] not in WORKER_ACTIONS:
            raise ValueError("이 앱에서 제공하는 기능이 아닙니다.")
        if not self.available():
            raise ValueError(
                "로컬 AI 환경을 찾지 못했습니다. ARION_AI_ROOT와 ai/.venv를 확인하세요."
            )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            str(self.project / p) for p in ("ai", "ai/src", "Data/generation")
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        python = self.python
        if request["action"] == "tune":
            # The server owns this path; clients cannot choose an executable.
            request = {
                **request,
                "cpu_python": str(self.python),
                "cpu_python_home": os.environ.get("PYTHONHOME"),
            }
        process = await asyncio.create_subprocess_exec(
            str(python),
            "-B",
            "-m",
            "localflight.cli",
            "worker",
            cwd=self.project,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if job:
            self.process = process
        try:
            out, err = await asyncio.wait_for(
                process.communicate(json.dumps(request).encode()),
                timeout=3610
                if job and request["action"] in {"adapt", "tune"}
                else 1800
                if job
                or request["action"]
                in {
                    "buffered_live_replay",
                    "buffered_whole_score",
                    "log_monitor",
                }
                else 30,
            )
            if process.returncode:
                raise ValueError(
                    err.decode(errors="replace")[-4000:]
                    or f"로컬 작업 실패 (종료 코드 {process.returncode})"
                )
            return json.loads(out)
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            if job:
                self.process = None

    def job_path(self, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("Invalid job ID")
        return self.root / "jobs" / (job_id + ".json")

    def create_job(self, request):
        if request["action"] not in ANALYSIS_JOB_ACTIONS:
            raise HTTPException(404, "이 앱에서 제공하는 기능이 아닙니다.")
        if self.live_busy:
            raise HTTPException(
                409,
                "실시간 비행 분석이 끝나면 새 로컬 AI 작업을 시작할 수 있습니다.",
            )
        if self.active:
            raise HTTPException(
                409, "다른 로컬 작업이 실행 중입니다. 완료하거나 중지해 주세요."
            )
        job_id = uuid.uuid4().hex
        row = dict(
            id=job_id,
            action=request["action"],
            status="queued",
            created_at=time.time(),
            request=request,
        )
        write(self.job_path(job_id), row)
        self.active = job_id
        self.task = asyncio.create_task(self.run_job(row, request))
        return row

    async def run_job(self, row, request):
        path = self.job_path(row["id"])
        row["status"] = "running"
        write(path, row)
        try:
            row["result"] = await self.call(request, job=True)
            row["status"] = "complete"
            if row["action"] == "admit_live":
                row["action"] = "prepare"
        except asyncio.CancelledError:
            row["status"] = "cancelled"
        except Exception as error:
            row.update(status="failed", error=str(error))
        finally:
            row["finished_at"] = time.time()
            write(path, row)
            self.active = None

    async def close(self):
        if self.task and not self.task.done():
            job_id = self.active
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                # Cancellation before the coroutine's first instruction bypasses
                # its finally.
                if job_id:
                    path = self.job_path(job_id)
                    row = read_job(path)
                    row.update(status="cancelled", finished_at=time.time())
                    write(path, row)
                    self.active = None

    def model_catalog(self):
        if (
            not self.available()
            or not self.project
            or not (
                self.project / "ai/learning/flight_models/real_adaptation.py"
            ).is_file()
        ):
            return []
        models = []
        for family, task, root in (
            (FLIGHT_MODELS, "inflight", self.inflight_root),
            (WHOLE_MODELS, "whole-run", self.inflight_root),
        ):
            if not root:
                continue
            for model, label in family:
                folder = root / model
                if all(
                    (folder / file).is_file()
                    for file in (
                        "fit/bundle.json",
                        "fit/model.safetensors",
                        "calibration/calibration.json",
                    )
                ):
                    models.append(
                        dict(id=model, task=task, label=label, root=str(root))
                    )
        return models

    def candidate_package(self, row):
        """Resolve a completed job to its server-owned candidate artifacts."""
        entries = (
            row.get("result", {})
            .get("flight_analysis", {})
            .get("candidates", [])
        )
        if (
            row["action"] not in CANDIDATE_ACTIONS
            or row["status"] != "complete"
            or not entries
        ):
            raise ValueError("완료된 파인튜닝 후보를 선택하세요.")
        output = Path(row["request"]["output"])
        if (
            output.parent
            not in {self.root / "analysis-jobs", self.root / "v02-jobs"}
            or not re.fullmatch(r"[a-f0-9]{32}", output.name)
            or output.is_symlink()
        ):
            raise ValueError("후보 모델의 저장 경로를 확인하세요.")
        known = {model["id"] for model in self.model_catalog()}
        models = {}
        for entry in entries:
            model = entry["model_id"]
            if model not in known:
                continue
            folder = output / model
            files = (
                folder / "candidate/bundle.json",
                folder / "candidate/model.safetensors",
                folder / "calibration.json",
                folder / "split.json",
            )
            if (
                not folder.is_symlink()
                and not (folder / "candidate").is_symlink()
                and all(p.is_file() and not p.is_symlink() for p in files)
            ):
                models[model] = str(folder)
        if not models:
            raise ValueError("후보 번들과 보정값을 찾을 수 없습니다.")
        first = entries[0]
        origin = first.get("input_origin")
        if not origin:
            source = row["request"]["logs"]["adaptation"][0]["manifest"]
            origin = json.loads(Path(source).read_text(encoding="utf-8"))[
                "origin"
            ]
        return dict(
            id=row["id"],
            profile_id=first["profile_id"],
            profile_name=first["profile_name"],
            origin=origin,
            models=list(models),
            paths=models,
            created_at=row["created_at"],
        )

    def candidate_selection(self, job_id):
        if not isinstance(job_id, str):
            raise ValueError("후보 작업 ID를 확인하세요.")
        row = read_job(self.job_path(job_id))
        choice = self.candidate_package(row)
        return dict(
            candidate_job=choice["id"],
            candidate_origin=choice["origin"],
            candidate_models=choice["paths"],
        )


def attach(app, root=None):
    service = LocalFlight(root)
    app.state.local_flight = service

    @app.get("/api/local-ai/catalog")
    async def catalog():
        if not service.available():
            return dict(
                available=False, models=[], reason="로컬 AI 실행환경 미설치"
            )
        models = service.model_catalog()
        return dict(
            available=bool(models),
            models=[
                {key: value for key, value in model.items() if key != "root"}
                for model in models
            ],
            device="cpu",
            reason=None if models else "비행 모델 경로를 확인하세요.",
        )

    @app.get("/api/local-ai/profiles")
    async def profiles():
        try:
            return await service.call(
                dict(action="profiles", data_root=str(service.root))
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/local-ai/profiles")
    async def save_profile(profile: dict):
        try:
            return await service.call(
                dict(
                    action="save_profile",
                    data_root=str(service.root),
                    profile=profile,
                )
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/local-ai/logs")
    async def import_log(file: UploadFile = File(...)):
        if service.active:
            raise HTTPException(409, "현재 로컬 작업 완료 후 가져오세요.")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".bin", ".ulg"}:
            raise HTTPException(
                422, "PX4 .ulg 또는 ArduPilot .BIN을 선택하세요."
            )
        folder = service.root / "inputs" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        name = Path(file.filename or "flight").name
        path = folder / name
        size = 0
        try:
            with path.open("xb") as stream:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > 256 * 1024 * 1024:
                        raise HTTPException(
                            413, "로그 한 개는 256 MiB 이하여야 합니다."
                        )
                    stream.write(chunk)
            return service.create_job(dict(action="inspect", path=str(path)))
        except Exception:
            path.unlink(missing_ok=True)
            folder.rmdir()
            raise
        finally:
            await file.close()

    @app.post("/api/local-ai/benchmark")
    async def benchmark():
        return service.create_job(dict(action="benchmark"))

    def completed(job_id, action):
        try:
            row = read_job(service.job_path(job_id))
        except (OSError, ValueError) as error:
            raise HTTPException(422, "작업 기록을 찾을 수 없습니다.") from error
        if row["action"] != action or row["status"] != "complete":
            raise HTTPException(422, "필요한 선행 작업이 완료되지 않았습니다.")
        return row

    @app.post("/api/local-ai/logs/{job_id}/reinspect")
    async def reinspect(job_id: str):
        previous = completed(job_id, "inspect")
        return service.create_job(
            dict(action="inspect", path=previous["request"]["path"])
        )

    view_lock = asyncio.Lock()
    view_cache = None

    @app.get("/api/local-ai/logs/{job_id}/monitor")
    async def log_monitor(job_id: str):
        nonlocal view_cache
        source = completed(job_id, "inspect")
        path = Path(source["request"]["path"])
        evidence = source["result"]
        try:
            async with view_lock:
                stat = path.stat()
                key = (path, stat.st_size, stat.st_mtime_ns, evidence["sha256"])
                if view_cache is None or view_cache[0] != key:
                    autopilot = evidence["autopilot"]
                    view = await service.call(
                        dict(
                            action="log_monitor",
                            path=str(path),
                            sha256=evidence["sha256"],
                            clocks=evidence["clocks"],
                            battery_instances=evidence.get("instances", {}).get(
                                "BAT"
                                if autopilot == "ardupilot"
                                else "battery_status",
                                {},
                            ),
                            primary_cores=evidence.get("selectors", {}).get(
                                "XKF4.PI", []
                            ),
                        )
                    )
                    view_cache = (key, view)
                return JSONResponse(view_cache[1])
        except (KeyError, ValueError, OSError, asyncio.TimeoutError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/local-ai/timeline")
    async def timeline(request: dict):
        try:
            log = completed(request["log_job"], "inspect")
            profile_id, version = (
                request["profile_id"],
                request["profile_version"],
            )
            if not re.fullmatch(
                r"[a-zA-Z0-9_-]{1,64}", profile_id
            ) or not re.fullmatch(r"[a-f0-9]{64}", version):
                raise ValueError("Invalid profile reference")
            profile = json.loads(
                (
                    service.root / "aircraft" / profile_id / (version + ".json")
                ).read_text(encoding="utf-8")
            )
            encoded = json.dumps(
                profile, sort_keys=True, ensure_ascii=False, allow_nan=False
            ).encode()
            if hashlib.sha256(encoded).hexdigest() != version:
                raise ValueError("Saved profile version changed")
            if "flight_interval" in request:
                intervals = (
                    log["result"].get("flight_events", {}).get("intervals", [])
                )
                index = request["flight_interval"]
                if (
                    type(index) is not int
                    or not 0 <= index < len(intervals)
                    or not intervals[index]["usable"]
                ):
                    raise ValueError(
                        "사용 가능한 자동 비행 구간을 선택하세요. 과거 로그는 다시 검사하세요."
                    )
                interval = intervals[index]
                settings = {k: interval[k] for k in ("start_us", "end_us")}
                settings["expected_source_sha256"] = log["result"]["sha256"]
                if interval["imu_instance"] is not None:
                    profile["imu_instance"] = interval["imu_instance"]
                    provenance = profile.setdefault("provenance", {})
                    provenance.setdefault("fields", {})["imu_instance"] = dict(
                        value=interval["imu_instance"],
                        status="logged_configuration",
                        source=interval["evidence"],
                        source_sha256=log["result"]["sha256"],
                    )
                settings["interval_evidence"] = interval["evidence"]
            else:
                settings = {k: request[k] for k in ("start_us", "end_us")}
            for key in (
                "clock_corrections",
                "fast_max_age_ms",
                "battery_max_age_ms",
            ):
                if key in request:
                    settings[key] = request[key]
            return service.create_job(
                dict(
                    action="timeline",
                    path=log["request"]["path"],
                    profile=profile,
                    settings=settings,
                )
            )
        except (KeyError, ValueError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/local-ai/prepare")
    async def prepare(request: dict):
        try:
            preview = completed(request["timeline_job"], "timeline")
            previous = preview["request"]
            settings = {
                **previous["settings"],
                **{
                    k: request[k]
                    for k in (
                        "interval_evidence",
                        "role",
                        "health",
                        "health_evidence",
                        "selected_segments",
                    )
                },
            }
            settings["expected_source_sha256"] = preview["result"][
                "source_sha256"
            ]
            return service.create_job(
                dict(
                    action="prepare",
                    path=previous["path"],
                    profile=previous["profile"],
                    settings=settings,
                    output=str(service.root / "prepared" / uuid.uuid4().hex),
                )
            )
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    def model_selection(request):
        available = {row["id"]: row["root"] for row in service.model_catalog()}
        models = request.get("models")
        if not service.inflight_root:
            raise HTTPException(404, "앱에서 실행하세요.")
        if (
            not isinstance(models, list)
            or not models
            or any(
                not isinstance(model, str) or model not in available
                for model in models
            )
            or len(set(models)) != len(models)
        ):
            raise HTTPException(422, "사용 가능한 모델을 선택하세요.")
        return dict(
            models=models,
            model_roots={model: available[model] for model in models},
            output=str(service.root / "analysis-jobs" / uuid.uuid4().hex),
        )

    @app.post("/api/local-ai/flight-models/analyze")
    async def analyze_logs(request: dict):
        selected = {}
        if request.get("candidate_job"):
            try:
                selected = service.candidate_selection(request["candidate_job"])
            except (KeyError, ValueError, OSError) as error:
                raise HTTPException(422, str(error)) from error
        options = model_selection(
            {"models": list(selected["candidate_models"])}
            if selected
            else request
        )
        job_id = request.get("prepared_job")
        if not isinstance(job_id, str):
            raise HTTPException(422, "준비된 로그를 선택하세요.")
        source = completed(job_id, "prepare")
        return service.create_job(
            dict(
                action="analyze_logs",
                manifest=source["result"]["manifest"],
                path=source["request"].get("path"),
                **options,
                **selected,
            )
        )

    @app.get("/api/local-ai/flight-models/candidates")
    async def list_candidates():
        rows = []
        for path in (service.root / "jobs").glob("*.json"):
            job = read_job(path)
            if (
                job["action"] not in CANDIDATE_ACTIONS
                or job["status"] != "complete"
            ):
                continue
            try:
                choice = service.candidate_package(job)
            except (KeyError, ValueError, OSError):
                continue
            choice.pop("paths")
            rows.append(choice)
        return JSONResponse(
            {
                "candidates": sorted(
                    rows, key=lambda r: r["created_at"], reverse=True
                )
            }
        )

    @app.post("/api/local-ai/flight-models/adapt")
    async def adapt_models(request: dict):
        options = model_selection(request)
        logs = request.get("logs")
        if not isinstance(logs, dict) or set(logs) != set(TRAINING_ROLES):
            raise HTTPException(422, "학습·보정·평가 자료를 각각 선택하세요.")
        ids, sources, days = set(), {}, {}
        selected = {}
        for role in TRAINING_ROLES:
            if not isinstance(logs[role], list) or not logs[role]:
                raise HTTPException(
                    422, "학습·보정·평가 자료를 각각 선택하세요."
                )
            selected[role] = []
            for entry in logs[role]:
                if not isinstance(entry, dict) or set(entry) != {
                    "job_id",
                    "date",
                }:
                    raise HTTPException(
                        422, "준비 구간과 수집 날짜를 지정하세요."
                    )
                job_id, day = entry["job_id"], entry["date"]
                if not isinstance(job_id, str) or job_id in ids:
                    raise HTTPException(
                        422, "같은 준비 구간을 중복 선택했습니다."
                    )
                ids.add(job_id)
                try:
                    if date.fromisoformat(day).isoformat() != day:
                        raise ValueError
                except (TypeError, ValueError) as error:
                    raise HTTPException(
                        422, "수집 날짜를 YYYY-MM-DD 형식으로 입력하세요."
                    ) from error
                result = completed(job_id, "prepare")["result"]
                health = result.get("health")
                if result.get("role") != role or not (
                    health == "confirmed_normal"
                    or (role == "evaluation" and health == "abnormal")
                ):
                    raise HTTPException(
                        422, "구간에 저장된 역할과 판정 근거를 확인하세요."
                    )
                source = result.get("source_sha256")
                if not source or sources.setdefault(source, (role, day)) != (
                    role,
                    day,
                ):
                    raise HTTPException(
                        422, "같은 원본에는 하나의 날짜와 역할만 지정하세요."
                    )
                if days.setdefault(day, role) != role:
                    raise HTTPException(
                        422, "같은 수집 날짜의 자료는 한 역할에 묶으세요."
                    )
                selected[role].append(
                    dict(manifest=result["manifest"], date=day)
                )
        return service.create_job(
            dict(action="adapt_models", logs=selected, **options)
        )

    @app.get(
        "/api/local-ai/flight-models/jobs/{job_id}/graphs/{model_id}/{index}"
    )
    async def prediction_graph(job_id: str, model_id: str, index: int):
        if (
            not service.inflight_root
            or model_id not in dict(FLIGHT_MODELS + WHOLE_MODELS)
            or index < 0
        ):
            raise HTTPException(404, "그래프를 찾을 수 없습니다.")
        try:
            row = read_job(service.job_path(job_id))
        except (OSError, ValueError) as error:
            raise HTTPException(404, "그래프를 찾을 수 없습니다.") from error
        if row["status"] != "complete" or row["action"] not in {
            "analyze_logs",
            "adapt_models",
        }:
            raise HTTPException(404, "그래프를 찾을 수 없습니다.")
        key = "analyses" if row["action"] == "analyze_logs" else "candidates"
        if not any(
            model["model_id"] == model_id and index < len(model["evaluation"])
            for model in row["result"]["flight_analysis"][key]
        ):
            raise HTTPException(404, "그래프를 찾을 수 없습니다.")
        path = Path(row["request"]["output"]) / model_id / f"{index}.json"
        if not path.is_file():
            raise HTTPException(404, "그래프 파일을 찾을 수 없습니다.")
        return FileResponse(path, media_type="application/json")

    @app.post("/api/local-ai/live-prepared")
    async def admit_live(request: dict):
        try:
            folder = app.state.local_live.folder(request["run_id"])
            result = json.loads(
                (folder / "result.json").read_text(encoding="utf-8")
            )
            if result["status"] != "complete":
                raise ValueError("보존 구간이 있는 종료된 비행이 필요합니다.")
            index = request["index"]
            if type(index) is not int or not 0 <= index < len(
                result["analyses"]
            ):
                raise ValueError("종료 후 구간을 선택하세요.")
            manifest = result["analyses"][index]["manifest"]
            # Paths are from the locally completed job, never supplied by the
            # client.
            if not Path(manifest).is_relative_to(folder / "completed"):
                raise ValueError("Live package path mismatch")
            job = service.create_job(
                dict(
                    action="admit_live",
                    manifest=manifest,
                    output=str(service.root / "prepared" / uuid.uuid4().hex),
                    role=request["role"],
                    health=request["health"],
                    evidence=request["evidence"],
                )
            )
            return job
        except (KeyError, ValueError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/local-ai/jobs")
    async def jobs():
        rows = [read_job(p) for p in (service.root / "jobs").glob("*.json")]
        rows = [
            row for row in rows if row.get("action") in ANALYSIS_JOB_ACTIONS
        ]
        for row in rows:
            if row["status"] == "running" and row["action"] in {
                "analyze_logs",
                "adapt_models",
            }:
                p = Path(row["request"]["output"]) / "progress.json"
                if p.is_file():
                    row["progress"] = json.loads(p.read_text(encoding="utf-8"))
        return JSONResponse(
            {
                "jobs": sorted(
                    rows, key=lambda r: r["created_at"], reverse=True
                ),
                "live_busy": service.live_busy,
            }
        )

    @app.post("/api/local-ai/jobs/{job_id}/cancel")
    async def cancel(job_id: str):
        if job_id != service.active:
            raise HTTPException(409, "실행 중인 작업이 아닙니다.")
        await service.close()
        return read_job(service.job_path(job_id))

    return service
