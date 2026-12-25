import { useEffect, useRef, useState } from "react";
import { Circuit, Drivers, Models, nice, useAPI } from "./data";
type Lane = {
  x: number;
  y: number;
  heading: number;
  speed: number;
  seconds: number;
  lap_time: number;
  laps: number;
  mean_speed: number;
  collisions: number;
  progress: number;
  completed: boolean;
};
type Packet = {
  human: Lane;
  ai: Lane;
  status: "racing" | "finished";
  reason: string;
};
const zero = (c: Circuit) => ({
  x: c.start[0],
  y: c.start[1],
  heading: c.start[2],
});
export function CircuitMap({ c, packet }: { c: Circuit; packet?: Packet }) {
  const points = c.line.map((p) => p.join(",")).join(" ");
  const e = c.ellipse;
  return (
    <svg
      className="circuit"
      viewBox="0 0 1000 720"
      role="img"
      aria-label={c.name + " circuit and ghost lanes"}
    >
      <defs>
        <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
          <path d="M32 0H0V32" fill="none" stroke="#373b41" strokeWidth="1" />
        </pattern>
      </defs>
      <rect width="1000" height="720" fill="#191c20" />
      <rect width="1000" height="720" fill="url(#grid)" />
      {e ? (
        <>
          <ellipse
            cx={e[0]}
            cy={e[1]}
            rx={e[2]}
            ry={e[3]}
            fill="#3b3e44"
            stroke="#c1c2c4"
            strokeWidth="4"
          />
          <ellipse
            cx={e[0]}
            cy={e[1]}
            rx={e[4]}
            ry={e[5]}
            fill="#1b1e22"
            stroke="#a1a2a6"
            strokeWidth="4"
          />
        </>
      ) : (
        <>
          <polygon
            points={points}
            fill="none"
            stroke="#dbd9d2"
            strokeLinejoin="round"
            strokeWidth={c.width + 5}
          />
          <polygon
            points={points}
            fill="none"
            stroke="#d93b42"
            strokeDasharray="16 16"
            strokeWidth={c.width + 5}
          />
          <polygon
            points={points}
            fill="none"
            stroke="#3b3e44"
            strokeWidth={c.width}
            strokeLinejoin="round"
          />
        </>
      )}
      <polygon
        points={points}
        fill="none"
        stroke="#9b9ba2"
        strokeDasharray="10 12"
        strokeWidth="2"
      />
      <g
        transform={`translate(${c.start[0]} ${c.start[1]}) rotate(${(c.start[2] * 180) / Math.PI})`}
      >
        <path
          d="M0 -31V31"
          stroke="white"
          strokeWidth="8"
          strokeDasharray="5 5"
        />
      </g>
      {(["ai", "human"] as const).map((k) => {
        const pose = packet?.[k] || zero(c);
        return (
          <g
            key={k}
            transform={`translate(${pose.x} ${pose.y}) rotate(${(pose.heading * 180) / Math.PI})`}
            opacity=".85"
          >
            <rect
              x="-22"
              y="-12"
              width="44"
              height="24"
              rx="6"
              fill={k === "ai" ? "#ff444d" : "#44b5ff"}
              stroke="white"
              strokeWidth="2"
            />
            <path d="M-10 -9H4L9 -7V7L4 9H-10Z" fill="#202328" />
            <path d="M16 -9V-5M16 5V9" stroke="white" strokeWidth="3" />
          </g>
        );
      })}
    </svg>
  );
}
export function Race() {
  const circuits = useAPI<Circuit[]>("circuits"),
    drivers = useAPI<Drivers>("drivers"),
    models = useAPI<Models>("models");
  const [id, track] = useState(""),
    [name, model] = useState(""),
    [who, profile] = useState("");
  const [packet, setPacket] = useState<Packet>(),
    [phase, status] = useState("Ready"),
    [error, fail] = useState("");
  const ws = useRef<WebSocket | null>(null),
    pressed = useRef(new Set<string>());
  const c = circuits.data?.find((t) => t.id === id) || circuits.data?.[0];
  const chosen = name || models.data?.metrics.winner || "",
    player = who || Object.keys(drivers.data?.profiles.players || {})[0] || "";
  const live = phase === "Racing" || phase === "Connecting";
  function send() {
    const s = ws.current,
      p = pressed.current;
    if (s?.readyState === WebSocket.OPEN)
      s.send(
        JSON.stringify({
          steering: Number(p.has("ArrowRight")) - Number(p.has("ArrowLeft")),
          throttle: Number(p.has("ArrowUp")) - Number(p.has("ArrowDown")),
        }),
      );
  }
  useEffect(() => {
    const keys = (e: KeyboardEvent) => {
      if (
        !ws.current ||
        !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)
      )
        return;
      e.preventDefault();
      if (e.repeat) return;
      if (e.type === "keydown") pressed.current.add(e.key);
      else pressed.current.delete(e.key);
      send();
    };
    const release = () => {
      pressed.current.clear();
      send();
    };
    window.addEventListener("keydown", keys);
    window.addEventListener("keyup", keys);
    window.addEventListener("blur", release);
    return () => {
      window.removeEventListener("keydown", keys);
      window.removeEventListener("keyup", keys);
      window.removeEventListener("blur", release);
      const s = ws.current;
      ws.current = null;
      s?.close();
    };
  }, []);
  function start() {
    if (!c || !chosen) return;
    ws.current?.close();
    pressed.current.clear();
    setPacket(undefined);
    fail("");
    status("Connecting");
    const query = new URLSearchParams({
      track: c.id,
      model: chosen,
      profile: chosen.startsWith("personalized") ? player : "",
    });
    const s = new WebSocket(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/race?${query}`,
    );
    ws.current = s;
    s.onmessage = (e) => {
      if (s !== ws.current) return;
      const p: Packet = JSON.parse(e.data);
      setPacket(p);
      status(p.status === "finished" ? "Finished" : "Racing");
      if (p.status === "finished") {
        ws.current = null;
        s.close();
      }
    };
    s.onclose = (e) => {
      if (ws.current !== s) return;
      ws.current = null;
      status("Disconnected");
      fail(
        e.reason ||
          "Race connection closed. Restart the local server or launch the desktop duel.",
      );
    };
  }
  const optionsChanged = () => {
    setPacket(undefined);
    status("Ready");
    fail("");
  };
  return (
    <>
      <div className="pagehead">
        <small>RACE CONTROL</small>
        <h1>
          Human <i>vs</i> AI
        </h1>
        <p>
          One lap. Two independent ghost lanes. Your keyboard against a frozen
          policy.
        </p>
      </div>
      <div className="garage">
        <section className="trackbox">
          <div className="paneltop">
            <b>{c?.name || "Circuit"}</b>
            <span className="signal">{phase}</span>
          </div>
          {c && <CircuitMap c={c} packet={packet} />}
          <div className="hud">
            {(["human", "ai"] as const).map((k) => (
              <div key={k} className={k}>
                <b>{k === "human" ? "YOU" : "AI"}</b>
                <strong>
                  {packet ? packet[k].speed.toFixed(0) : "—"}{" "}
                  <small>px/s</small>
                </strong>
                <span>
                  Lap {packet ? packet[k].lap_time.toFixed(2) + " s" : "—"} ·
                  Hits {packet?.[k].collisions ?? "—"}
                </span>
              </div>
            ))}
          </div>
          <div className="touch">
            {["ArrowLeft", "ArrowDown", "ArrowUp", "ArrowRight"].map((k, i) => (
              <button
                key={k}
                aria-label={k}
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  pressed.current.add(k);
                  send();
                }}
                onLostPointerCapture={() => {
                  pressed.current.delete(k);
                  send();
                }}
              >
                {["←", "↓", "↑", "→"][i]}
              </button>
            ))}
          </div>
        </section>
        <aside className="panel setup">
          <small>STARTING GRID</small>
          <h2>Race setup</h2>
          <label>
            Circuit
            <select
              disabled={live}
              value={c?.id || ""}
              onChange={(e) => {
                track(e.target.value);
                optionsChanged();
              }}
            >
              {circuits.data?.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            AI opponent
            <select
              disabled={live}
              value={chosen}
              onChange={(e) => {
                model(e.target.value);
                optionsChanged();
              }}
            >
              {Object.keys(models.data?.metrics.validation || {}).map((k) => (
                <option key={k} value={k}>
                  {nice(k)}
                </option>
              ))}
            </select>
          </label>
          {chosen.startsWith("personalized") && (
            <label>
              Training profile
              <select
                value={player}
                disabled={live}
                onChange={(e) => {
                  profile(e.target.value);
                  optionsChanged();
                }}
              >
                {Object.keys(drivers.data?.profiles.players || {}).map((k) => (
                  <option value={k} key={k}>
                    {nice(k)}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button
            className="primary"
            disabled={
              !c || !chosen || (chosen.startsWith("personalized") && !player)
            }
            onClick={start}
          >
            {phase === "Ready" ? "Start race" : "Restart race"} ↗
          </button>
          <button
            disabled={phase !== "Racing"}
            onClick={() => ws.current?.send('{"finish":true}')}
          >
            Finish race
          </button>
          <p>
            ↑ Accelerate · ↓ Brake / reverse
            <br />← → Steer · 30 s time limit
          </p>
          {(error || circuits.error || models.error || drivers.error) && (
            <p role="alert">
              {error || circuits.error || models.error || drivers.error}
              <br />
              Desktop: <code>python -m game.duel</code>
            </p>
          )}
        </aside>
      </div>
      {phase === "Finished" && packet && (
        <section className="panel">
          <small>{packet.reason}</small>
          <h2>Race comparison</h2>
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {[
                    "Lane",
                    "Status",
                    "Laps",
                    "Elapsed",
                    "Progress",
                    "Mean speed",
                    "Collisions",
                  ].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(["human", "ai"] as const).map((k) => (
                  <tr key={k}>
                    <td>{nice(k)}</td>
                    <td>
                      {packet[k].completed ? "Lap complete" : "Incomplete"}
                    </td>
                    <td>{packet[k].laps}</td>
                    <td>{packet[k].seconds.toFixed(2)} s</td>
                    <td>{(100 * packet[k].progress).toFixed(1)}%</td>
                    <td>{packet[k].mean_speed.toFixed(1)} px/s</td>
                    <td>{packet[k].collisions}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
