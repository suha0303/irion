"""Check live CPU analysis, staleness and end-of-flight results."""

import socket

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from arion.contracts import SourceConfig
from arion.main import create_app


def test_udp_bind_address_accepts_lan_not_arbitrary_hostname():
    assert SourceConfig(host="0.0.0.0").host == "0.0.0.0"
    assert SourceConfig(host="192.168.1.10").host == "192.168.1.10"
    with pytest.raises(ValueError):
        SourceConfig(host="example.com")


def test_live_analysis_requires_udp_and_model_root(tmp_path, monkeypatch):
    monkeypatch.delenv("ARION_MODEL_ROOT", raising=False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with TestClient(create_app(tmp_path)) as client:
        response = client.post(
            "/api/sessions", json={"kind": "udp", "port": port}
        )
        run_id = response.json()["run_id"]
        url = f"/api/sessions/{run_id}/local-ai"
        assert client.get(url).json()["buffered_available"] is False
        refused = client.post(url, json={})
        assert refused.status_code == 422
        assert "비행 모델 경로" in refused.json()["detail"]
        assert client.post(f"/api/sessions/{run_id}/finish").status_code == 200


def test_configured_ui_port_websocket_origin(tmp_path, monkeypatch):
    monkeypatch.setenv("ARION_PORT", "8879")
    with TestClient(create_app(tmp_path)) as client:
        m = client.post(
            "/api/sessions",
            json=dict(kind="normalized", profile_id="normalized_flight_v1"),
        ).json()
        url = f"/api/ws/runs/{m['run_id']}"
        with client.websocket_connect(
            url, headers={"origin": "http://127.0.0.1:8879"}
        ) as ws:
            assert ws.receive_json()["frame"]["run_id"] == m["run_id"]
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                url, headers={"origin": "http://example.com:8879"}
            ):
                pass
