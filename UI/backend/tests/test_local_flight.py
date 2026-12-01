"""Check local CPU jobs, immutable profiles and API validation."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from arion.local_flight import LocalFlight
from arion.main import create_app


def test_missing_model_root_keeps_the_app_available(tmp_path, monkeypatch):
    monkeypatch.delenv("ARION_MODEL_ROOT", raising=False)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/health").json()["model_count"] == 0
        response = client.get("/api/local-ai/catalog")
        assert response.status_code == 200
        assert not response.json()["available"]
        assert response.json()["models"] == []


def test_upload_type_and_cancel_ownership(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert (
            client.post(
                "/api/local-ai/logs", files={"file": ("x.txt", b"no")}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/local-ai/jobs/" + "a" * 32 + "/cancel"
            ).status_code
            == 409
        )


def test_cancel_before_worker_starts_and_restart(tmp_path):
    async def run():
        service = LocalFlight(tmp_path)
        job = service.create_job(dict(action="inspect"))
        await service.close()
        assert service.active is None
        assert (
            json.loads(service.job_path(job["id"]).read_text(encoding="utf-8"))[
                "status"
            ]
            == "cancelled"
        )
        with pytest.raises(ValueError):
            service.job_path("../../other")

    asyncio.run(run())
    path = tmp_path / "jobs" / ("b" * 32 + ".json")
    path.write_text(
        json.dumps(dict(id="b" * 32, status="running", created_at=0)),
        encoding="utf-8",
    )
    LocalFlight(tmp_path)
    assert (
        json.loads(path.read_text(encoding="utf-8"))["status"] == "interrupted"
    )


def test_existing_analysis_record_is_exposed_without_rewriting_it(tmp_path):
    data = tmp_path / "local-ai/jobs"
    data.mkdir(parents=True)
    path = data / ("a" * 32 + ".json")
    old = dict(
        id="a" * 32,
        action="v02_analyze",
        status="complete",
        created_at=1,
        request={"action": "v02_analyze"},
        result={"v02": {"analyses": []}},
    )
    original = json.dumps(old)
    path.write_text(original, encoding="utf-8")
    with TestClient(create_app(tmp_path)) as client:
        (job,) = client.get("/api/local-ai/jobs").json()["jobs"]
        assert job["action"] == job["request"]["action"] == "analyze_logs"
        assert job["result"] == {"flight_analysis": {"analyses": []}}
    assert path.read_text(encoding="utf-8") == original


def test_record_only_profile_fields_optional_and_legacy_log_reinspection(
    tmp_path,
):
    with TestClient(create_app(tmp_path)) as client:
        p = dict(
            schema="drone.real-aircraft/1",
            autopilot="ardupilot",
            rotor_count=4,
            series_cells=12,
            capacity_ah=44,
            motor_channels=dict(
                front_right=1, front_left=3, rear_right=4, rear_left=2
            ),
            output_min=1000,
            output_max=2000,
            imu_instance=1,
            battery_instance=0,
            actuator_instance=0,
        )
        response = client.post("/api/local-ai/profiles", json=p)
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["profile"]["id"].startswith("aircraft-")
        assert saved["eligibility"]["profile_complete"]
        assert saved["eligibility"]["log_missing_fields"] == []
        assert (
            client.post(
                "/api/local-ai/logs/" + "a" * 32 + "/reinspect"
            ).status_code
            == 422
        )


def test_auto_interval_keeps_saved_profile_and_binds_source(
    tmp_path, monkeypatch
):
    app = create_app(tmp_path)
    with TestClient(app) as client:
        profile = dict(
            schema="drone.real-aircraft/1",
            autopilot="ardupilot",
            rotor_count=4,
            series_cells=12,
            capacity_ah=44,
            motor_channels=dict(
                front_right=1, front_left=3, rear_right=4, rear_left=2
            ),
            output_min=1000,
            output_max=2000,
            imu_instance=1,
            battery_instance=0,
            actuator_instance=0,
        )
        saved = client.post("/api/local-ai/profiles", json=profile).json()
        root = tmp_path / "local-ai"
        job_id = "a" * 32
        (root / "jobs").mkdir(exist_ok=True)
        (root / "jobs" / f"{job_id}.json").write_text(
            json.dumps(
                dict(
                    id=job_id,
                    action="inspect",
                    status="complete",
                    request=dict(path=str(tmp_path / "fixture.BIN")),
                    result=dict(
                        sha256="b" * 64,
                        flight_events=dict(
                            intervals=[
                                dict(
                                    index=0,
                                    start_us=1_000_000,
                                    end_us=20_000_000,
                                    imu_instance=0,
                                    usable=True,
                                    evidence="test events",
                                )
                            ]
                        ),
                    ),
                )
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            LocalFlight, "create_job", lambda self, request: request
        )
        body = dict(
            log_job=job_id,
            profile_id=saved["profile"]["id"],
            profile_version=saved["version"],
            flight_interval=0,
        )
        result = client.post("/api/local-ai/timeline", json=body)
        assert result.status_code == 200, result.text
        assert result.json()["profile"]["imu_instance"] == 0
        assert result.json()["settings"]["expected_source_sha256"] == "b" * 64
        assert result.json()["settings"]["start_us"] == 1_000_000
        assert (
            client.get("/api/local-ai/profiles").json()["profiles"][0][
                "profile"
            ]["imu_instance"]
            == 1
        )
        for bad in (True, -1, 3, "0"):
            assert (
                client.post(
                    "/api/local-ai/timeline",
                    json={**body, "flight_interval": bad},
                ).status_code
                == 422
            )
