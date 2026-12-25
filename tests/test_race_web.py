"""Wire contracts for the optional React/FastAPI demo."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import app as web
from ml.tournament.race import Lane

client = TestClient(web.app, base_url="http://localhost")


def test_tracks_and_missing_artifact(tmp_path, monkeypatch):
    circuits = client.get("/api/circuits").json()
    assert [item["id"] for item in circuits] == list(web.TRACK_MAP)
    assert circuits[0]["line"][0] == list(web.TRACK_MAP[circuits[0]["id"]].centerline[0])
    monkeypatch.setattr(web, "CLUSTERS", tmp_path)
    assert client.get("/api/drivers").status_code == 503
    assert client.get("/assets-local/font/invalid").status_code == 404


@pytest.mark.parametrize("url,headers", [
    ("/ws/race?track=kart_01&model=invalid", {}),
    ("/ws/race?track=unknown&model=general_rf", {}),
    ("/ws/race?track=kart_01&model=general_rf", {"origin":"http://other.invalid"}),
])
def test_rejects_invalid_race(url, headers):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("ws://localhost"+url, headers=headers) as ws:
            ws.receive_json()
    assert exc.value.code == 1008


@pytest.mark.skipif(not (web.MODELS/"general_rf.joblib").exists(), reason="Local trained artifacts required")
def test_live_policy_matches_independent_game_lane():
    track = web.TRACK_MAP["kart_01"]
    ai = Lane(track)
    policy = web.Policy.load("general_rf", directory=web.MODELS)
    with client.websocket_connect("ws://localhost/ws/race?track=kart_01&model=general_rf") as ws:
        ws.send_json({"steering":0,"throttle":1})
        for _ in range(4):
            ai.advance(ai.decision(policy))
            state = ws.receive_json()
            assert state["ai"] == web.snapshot(ai)
        assert state["human"]["speed"] > 0
        ws.send_json({"finish":True})
        while state["status"] != "finished":
            state = ws.receive_json()
        assert state["reason"] == "Manual finish"


@pytest.mark.skipif(not (web.MODELS/"general_rf.joblib").exists(), reason="Local trained artifacts required")
def test_invalid_control():
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("ws://localhost/ws/race?track=kart_01&model=general_rf") as ws:
            ws.send_json({"steering":2,"throttle":True})
            while True:
                ws.receive_json()
    assert exc.value.code == 1008


@pytest.mark.skipif(not (web.MODELS/"metrics.json").exists(), reason="Local analytics required")
def test_published_metrics_and_training_trace():
    assert client.get("/api/models").json()["metrics"] == json.loads((web.MODELS/"metrics.json").read_text())
    data = client.get("/api/dataset").json()
    assert data["rows"] == sum(s["observations"] for s in data["splits"])
    train = next(s for s in data["sessions"] if s["split"]=="train")
    assert len(client.get("/api/trace/"+train["session_id"]).json()) == 200
    held = next(s for s in data["sessions"] if s["split"]=="test")
    assert client.get("/api/trace/"+held["session_id"]).status_code == 404
