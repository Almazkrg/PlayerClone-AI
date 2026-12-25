"""Local analytics and authoritative two-lane races for PlayerClone Race Lab."""
import asyncio
import csv
from functools import lru_cache
import json
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from game.session import Controls, SAMPLE_INTERVAL
from game.track import TRACKS, starting_position
from ml.cloning.policy import Policy
from ml.tournament.race import Lane

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
FEATURES = DATA / "processed/features/synthetic/pre_action"
CLUSTERS = DATA / "processed/clustering/synthetic/pre_action"
MODELS = DATA / "processed/cloning/synthetic/pre_action"
TRACK_MAP = {t.track_id: t for t in TRACKS}
POLICIES = ("general_rf", "personalized_rf", "general_mlp", "personalized_mlp")
app = FastAPI(title="PlayerClone Race Lab", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@app.exception_handler(FileNotFoundError)
async def missing(request, exc):
    return JSONResponse({"detail": f"Missing {Path(exc.filename).name}. Follow the artifact setup in README.md."}, status_code=503)


@app.get("/api/circuits")
def circuits():
    return [dict(id=t.track_id, name=t.name, line=t.centerline, width=t.road_width, start=starting_position(t),
                 ellipse=None if t.route else [t.center_x,t.center_y,t.outer_rx,t.outer_ry,t.inner_rx,t.inner_ry])
            for t in TRACKS]


@app.get("/api/dataset")
def dataset():
    overview = read(DATA/"local/eda/eda_summary.json")["overview"]
    sessions = rows(FEATURES/"behaviour_features.csv")
    return dict(rows=overview["quality"]["rows"], hz=overview["actual_hz"], splits=overview["splits"],
                sessions=sessions, source="synthetic")


@lru_cache(maxsize=1)
def traces(mtime):
    samples = {}
    with (FEATURES/"cloning_features.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train":
                trace = samples.setdefault(row["session_id"], [])
                if len(trace) < 200:
                    trace.append([float(row[k]) for k in ("observation_timestamp","speed","steering","throttle")])
    return samples


@app.get("/api/trace/{session_id}")
def trace(session_id: str):
    samples = traces((FEATURES/"cloning_features.csv").stat().st_mtime_ns)
    if session_id not in samples:
        raise HTTPException(404, "Unknown training session")
    return samples[session_id]


@app.get("/api/drivers")
def drivers():
    return dict(profiles=read(CLUSTERS/"profiles.json"),metrics=read(CLUSTERS/"metrics.json"),
                points=rows(CLUSTERS/"assignments.csv"))


@app.get("/api/models")
def models():
    return dict(metrics=read(MODELS/"metrics.json"), latency=read(MODELS.with_suffix(".latency.json")))


@app.get("/api/tournament")
def tournament():
    return rows(DATA/"processed/tournament/leaderboard.csv")


@app.get("/assets-local/font/{weight}")
def font(weight: str):
    if weight not in ("Regular","Bold"):
        raise HTTPException(404)
    return FileResponse(BASE/f"game/fonts/Play-{weight}.ttf",media_type="font/ttf")


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    steering: int = Field(ge=-1, le=1)
    throttle: int = Field(ge=-1, le=1)


def snapshot(lane):
    car = lane.session.car
    return dict(**lane.result(), x=car.x, y=car.y, heading=car.heading, speed=car.speed, lap_time=(lane.session.lap_times[-1] if lane.session.lap_times else lane.session.lap_time))


@app.websocket("/ws/race")
async def race(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin and (urlsplit(origin).netloc != ws.headers["host"] or urlsplit(origin).scheme not in ("http","https")):
        await ws.close(code=1008)
        return
    await ws.accept()
    query = ws.query_params
    model, player, track = (query.get(k,"") for k in ("model","profile","track"))
    if model not in POLICIES or track not in TRACK_MAP or set(query)-{"model","profile","track"}:
        await ws.close(1008,"Unknown policy or track")
        return
    try:
        profiles = read(CLUSTERS/"profiles.json")["players"] if model.startswith("personalized") else {}
        if (profiles and player not in profiles) or (not profiles and player):
            await ws.close(1008,"Unknown profile")
            return
        policy = await asyncio.to_thread(Policy.load,model,player or None,MODELS)
    except FileNotFoundError:
        await ws.close(1011,"Missing local policy artifacts")
        return
    human, ai = Lane(TRACK_MAP[track]), Lane(TRACK_MAP[track])
    controls = Controls()
    clock = asyncio.get_running_loop()
    deadline = clock.time()
    try:
        for tick in range(600):
            deadline += SAMPLE_INTERVAL
            while (remaining := deadline-clock.time()) > 0:
                try:
                    message = json.loads(await asyncio.wait_for(ws.receive_text(),remaining))
                except asyncio.TimeoutError:
                    break
                if isinstance(message, dict) and set(message) == {"finish"} and message["finish"] is True:
                    await ws.send_json(dict(status="finished",reason="Manual finish",human=snapshot(human),ai=snapshot(ai)))
                    await ws.close()
                    return
                controls = Controls(**Command.model_validate(message).model_dump())
            human.advance(controls)
            if not ai.session.lap_times:
                ai.advance(ai.decision(policy))
            done = tick==599 or bool(human.session.lap_times and ai.session.lap_times)
            await ws.send_json(dict(status="finished" if done else "racing", reason=("Time limit" if tick==599 else "Both finished") if done else "",
                                    human=snapshot(human), ai=snapshot(ai)))
            if done:
                await ws.close()
                break
    except (ValidationError, ValueError, KeyError):
        await ws.close(1008,"Expected integer steering and throttle in {-1,0,1}")
    except WebSocketDisconnect:
        pass


dist = BASE/"frontend/dist"
if dist.is_dir():
    app.mount("/",StaticFiles(directory=dist,html=True),name="website")
