"""Verify five-model scoring with synthetic UDP after the installed-app smoke."""

import argparse
import socket
import time
from pathlib import Path

import release_check
from pymavlink.dialects.v20 import common


EXERCISE_MODEL = "inflight-lstm-32x2"


def read(response):
    response.raise_for_status()
    return response.json()


def send_synthetic_flight(port):
    mav = common.MAVLink(None, srcSystem=1, srcComponent=1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        start = time.monotonic()
        for frame in range(270):
            ms = (frame + 1) * 100
            armed = 128 if frame < 265 else 0
            landed = 2 if 8 <= frame < 260 else 1
            messages = (
                mav.heartbeat_encode(2, 12, armed, 0, 4),
                mav.extended_sys_state_encode(0, landed),
                mav.attitude_encode(ms, 0, 0, 0, 0.01, 0.02, 0.03),
                mav.attitude_target_encode(ms, 0, [1, 0, 0, 0], 0, 0, 0, 0.4),
                mav.highres_imu_encode(
                    ms * 1000, 0, 0, -9.81, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 7, 0
                ),
                mav.local_position_ned_encode(ms, 0, 0, -3, 0, 0, -0.1),
                mav.position_target_local_ned_encode(
                    ms, 1, 0, 0, 0, -3, 0, 0, -0.1, 0, 0, 0, 0, 0
                ),
                mav.servo_output_raw_encode(
                    ms * 1000, 0, 1400, 1400, 1400, 1400, 0, 0, 0, 0
                ),
                mav.battery_status_encode(
                    0, 0, 0, 2500, [4000] * 4 + [65535] * 6,
                    800, 10 + frame, 10 + frame, 90
                ),
            )
            payload = []
            for message in messages:
                payload.append(message.pack(mav))
                mav.seq = (mav.seq + 1) % 256
            sender.sendto(b"".join(payload), ("127.0.0.1", port))
            time.sleep(max(0.0, start + (frame + 1) / 10 - time.monotonic()))


def check_live(client):
    profile = read(client.get("/api/local-ai/profiles"))["profiles"][0]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    identity = {"source_system": 1, "source_component": 1}
    session = read(client.post("/api/sessions", json={
        "kind": "udp", "host": "127.0.0.1", "port": port, **identity
    }))
    session_path = f"/api/sessions/{session['run_id']}"
    state_path = session_path + "/local-ai"
    state = read(client.post(state_path, json={
        "profile_version": profile["version"],
        "scope": "simulation_test",
        "imu_id": 0,
        **identity,
    }))
    assert len(state["forecast_models"]) == 5
    assert EXERCISE_MODEL in state["forecast_models"]
    send_synthetic_flight(port)
    read(client.post(session_path + "/finish", json={}))

    def finished():
        state = read(client.get(state_path))
        if state["status"] == "error":
            raise RuntimeError(state)
        return state if state["status"] == "finished" else None

    state = release_check.wait_for(finished, 25)
    forecasts = {
        model: summary["scored_frames"]
        for model, summary in state["buffered_summary"]["model_summaries"].items()
    }
    assert len(forecasts) == 5 and EXERCISE_MODEL in forecasts
    assert all(count > 0 for count in forecasts.values())
    whole = state["whole_summary"]
    assert len(whole["models"]) == 4 and whole["valid_frames"] > 0
    assert all(model["score"] is not None for model in whole["models"])
    assert read(client.get(state_path + "/buffered-chart"))
    return {
        "inflight_scored": forecasts,
        "whole_models": len(whole["models"]),
        "whole_valid_frames": whole["valid_frames"],
    }


def main(core, output):
    analyze = release_check.analyze

    def exercise(client, fixture):
        result = analyze(client, fixture)
        result["synthetic_live"] = check_live(client)
        return result

    release_check.analyze = exercise
    release_check.run(core, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.core.resolve(), args.output.resolve())
