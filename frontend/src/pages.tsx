import { useState } from "react";
import { CarArt, Helmet, colors } from "./art";
import { Plot } from "./plot";
import { Dataset, Drivers, Models, Row, nice, pct, useAPI } from "./data";
export function Head({
  tag,
  title,
  desc,
}: {
  tag: string;
  title: string;
  desc: string;
}) {
  return (
    <header className="pagehead">
      <small>{tag}</small>
      <h1>{title}</h1>
      <p>{desc}</p>
    </header>
  );
}
function Notice({ msg }: { msg?: string }) {
  return (
    <p role="status" className="notice">
      {msg || "Loading local artifacts…"}
    </p>
  );
}
function Stats({ items }: { items: [string, string, string][] }) {
  return (
    <div className="stats">
      {items.map(([k, v, d]) => (
        <div key={k}>
          <small>{k}</small>
          <strong>{v}</strong>
          <span>{d}</span>
        </div>
      ))}
    </div>
  );
}
function Select({
  text,
  values,
  value,
  set,
}: {
  text: string;
  values: string[];
  value: string;
  set: (v: string) => void;
}) {
  return (
    <label>
      {text}
      <select value={value} onChange={(e) => set(e.target.value)}>
        {values.map((k) => (
          <option key={k} value={k}>
            {nice(k)}
          </option>
        ))}
      </select>
    </label>
  );
}
const unique = (rows: Row[], k: string) =>
  Array.from(new Set(rows.map((r) => r[k]))).sort();
export function Overview() {
  const d = useAPI<Dataset>("dataset"),
    m = useAPI<Models>("models");
  return (
    <>
      <section className="hero">
        <div className="livery" />
        <div className="herotext">
          <small>
            <em /> MOTORSPORT INTELLIGENCE
          </small>
          <h1>
            PlayerClone
            <span>
              AI<span className="period">.</span>
            </span>
          </h1>
          <p>
            From driver telemetry to a racing policy. Explore the experiment,
            then take the wheel against its AI.
          </p>
          <a className="primary" href="#race">
            Enter race control <b>↗</b>
          </a>{" "}
          <a className="textlink" href="#dataset">
            Explore data →
          </a>
        </div>
        <CarArt />
        <div className="herofig">PC—AI &nbsp; / &nbsp; PROTOTYPE STUDY</div>
      </section>
      {d.data && m.data ? (
        <Stats
          items={[
            [
              "Telemetry samples",
              d.data.rows.toLocaleString(),
              "Pre-action observations",
            ],
            [
              "Drive sessions",
              String(d.data.sessions.length),
              "Synthetic pilot dataset",
            ],
            [
              "Trained policies",
              String(Object.keys(m.data.metrics.validation).length),
              "RF and MLP families",
            ],
            [
              "Test joint accuracy",
              pct(m.data.metrics.test[m.data.metrics.winner].joint),
              nice(m.data.metrics.winner),
            ],
          ]}
        />
      ) : (
        <Notice msg={d.error || m.error} />
      )}
      <div className="sectionline">
        <div>
          <small>THE EXPERIMENT</small>
          <h2>Inside the race lab</h2>
        </div>
        <span>Synthetic driving study</span>
      </div>
      <div className="features">
        {[
          [
            "dataset",
            "Telemetry",
            "Explore the signals behind each recorded action.",
            "trace",
          ],
          [
            "drivers",
            "Driver intelligence",
            "Compare training profiles across scripted drivers.",
            "helmet",
          ],
          [
            "tournament",
            "Race results",
            "Inspect lap times and collisions from frozen policies.",
            "flag",
          ],
        ].map(([url, title, desc, icon]) => (
          <a href={"#" + url} key={url} className="feature">
            <div className="featureart">
              {icon === "helmet" ? (
                <Helmet i={1} />
              ) : icon === "flag" ? (
                <div className="flag" />
              ) : (
                <svg viewBox="0 0 300 65" aria-hidden="true">
                  <path
                    d="M0 50H59L66 44L75 46L93 12L103 50L111 47L119 36L129 41L149 21L167 28L180 8L189 32L204 24L216 39H300"
                    stroke="#ef5259"
                    fill="none"
                    strokeWidth="2"
                  />
                </svg>
              )}
            </div>
            <h3>
              {title}
              <b>↗</b>
            </h3>
            <p>{desc}</p>
          </a>
        ))}
      </div>
      <p className="footnote">
        Telemetry comes from scripted drivers. Real human imitation has not been
        validated.
      </p>
    </>
  );
}
export function Analysis() {
  const d = useAPI<Dataset>("dataset");
  const [driver, setDriver] = useState("All"),
    [track, setTrack] = useState("All"),
    [field, setField] = useState("mean_abs_speed");
  const filtered =
    d.data?.sessions.filter(
      (r) =>
        (driver === "All" || r.player_id === driver) &&
        (track === "All" || r.track_id === track),
    ) || [];
  const train = filtered.filter((r) => r.split === "train"),
    sample = train[0];
  const trace = useAPI<number[][]>(
    sample ? "trace/" + sample.session_id : null,
  );
  if (!d.data) return <Notice msg={d.error} />;
  return (
    <>
      <Head
        tag="DATA ACQUISITION"
        title="Telemetry & behaviour"
        desc="Inspect training runs and the session-level split of the synthetic pilot."
      />
      <div className="filters">
        <Select
          text="Driver"
          values={["All", ...unique(d.data.sessions, "player_id")]}
          value={driver}
          set={setDriver}
        />
        <Select
          text="Circuit"
          values={["All", ...unique(d.data.sessions, "track_id")]}
          value={track}
          set={setTrack}
        />
      </div>
      <div className="twocol">
        <section className="panel">
          <small>TRAINING SAMPLE</small>
          <h2>Speed trace</h2>
          <p>
            {sample && nice(sample.player_id)} · {sample?.track_id} · first 200
            observations
          </p>
          {trace.data ? (
            <Plot
              title="Recorded speed versus seconds"
              config={{
                type: "line",
                data: {
                  datasets: [
                    {
                      label: "Speed (px/s)",
                      data: trace.data.map(([x, y]) => ({ x, y })),
                      borderColor: colors[0],
                      pointRadius: 0,
                    },
                  ],
                },
                options: {
                  scales: {
                    x: {
                      type: "linear",
                      title: { display: true, text: "Elapsed seconds" },
                    },
                  },
                },
              }}
            />
          ) : (
            <Notice msg={trace.error} />
          )}
        </section>
        <section className="panel">
          <small>SESSION ISOLATION</small>
          <h2>Split distribution</h2>
          {["train", "validation", "test"].map((s, i) => {
            const n = filtered.filter((r) => r.split === s).length;
            return (
              <div className="split" key={s}>
                <span>
                  {nice(s)} <b>{n} sessions</b>
                </span>
                <div>
                  <i
                    style={{
                      width: pct(n / Math.max(1, filtered.length)),
                      background: colors[i],
                    }}
                  />
                </div>
              </div>
            );
          })}
          <p>
            {filtered.length} matching sessions · {d.data.hz.toFixed(1)} Hz
          </p>
        </section>
      </div>
      <section className="panel">
        <div className="paneltop">
          <h2>Behaviour comparison</h2>
          <Select
            text="Measurement"
            values={[
              "mean_abs_speed",
              "steering_changes_per_s",
              "collision_interval_ratio",
              "acceleration_ratio",
            ]}
            value={field}
            set={setField}
          />
        </div>
        <Plot
          title={nice(field) + " by training run"}
          config={{
            type: "bar",
            data: {
              labels: train.map((r) => nice(r.player_id) + " / " + r.track_id),
              datasets: [
                {
                  label: nice(field),
                  data: train.map((r) => Number(r[field])),
                  backgroundColor: "#ed4954",
                },
              ],
            },
          }}
        />
      </section>
    </>
  );
}
export function Intelligence() {
  const d = useAPI<Drivers>("drivers");
  const [a, setA] = useState(""),
    [b, setB] = useState(""),
    [group, setGroup] = useState("kmeans");
  if (!d.data) return <Notice msg={d.error} />;
  const { profiles: p, metrics: m, points } = d.data,
    ids = Object.keys(p.players),
    first = a || ids[0],
    second = b || ids[1],
    fields = [
      "mean_abs_speed",
      "steering_changes_per_s",
      "mean_corner_abs_speed",
      "mean_sensor_front",
      "acceleration_ratio",
    ];
  const val = (id: string, f: string) => p.players[id][p.fields.indexOf(f)];
  return (
    <>
      <Head
        tag="UNSUPERVISED LEARNING"
        title="Driver intelligence"
        desc="Profiles average each simulated driver's training sessions. Helmet liveries identify drivers only."
      />
      <div className="drivers">
        {ids.map((id, i) => (
          <article
            key={id}
            className="driver"
            style={{ borderTopColor: colors[i] }}
          >
            <Helmet i={i} />
            <small>TRAINING PROFILE</small>
            <h3>{nice(id)}</h3>
            <p>
              {val(id, "mean_abs_speed").toFixed(1)} px/s mean speed
              <br />
              {val(id, "steering_changes_per_s").toFixed(2)} steering changes/s
            </p>
          </article>
        ))}
      </div>
      <div className="twocol">
        <section className="panel">
          <h2>Profile comparison</h2>
          <div className="filters">
            <Select text="Driver A" values={ids} value={first} set={setA} />
            <Select text="Driver B" values={ids} value={second} set={setB} />
          </div>
          <Plot
            title="Relative training profile means"
            config={{
              type: "radar",
              data: {
                labels: [
                  "Speed",
                  "Steering rate",
                  "Corner speed",
                  "Front sensor",
                  "Acceleration ratio",
                ],
                datasets: [first, second].map((id, i) => ({
                  label: nice(id),
                  data: fields.map(
                    (f) =>
                      val(id, f) /
                      (Math.max(...ids.map((k) => val(k, f))) || 1),
                  ),
                  borderColor: colors[i],
                  backgroundColor: colors[i] + "22",
                })),
              },
              options: {
                scales: {
                  r: {
                    min: 0,
                    max: 1,
                    ticks: { display: false },
                    grid: { color: "#464650" },
                    angleLines: { color: "#44444a" },
                  },
                },
              },
            }}
          />
          <p>
            Each axis is divided by the largest driver mean for that feature.
          </p>
        </section>
        <section className="panel">
          <h2>PCA projection</h2>
          <Select
            text="Colour sessions by"
            values={["kmeans", "gmm", "track_id", "player_id"]}
            value={group}
            set={setGroup}
          />
          <Plot
            title="Two-dimensional PCA of session behaviour"
            config={{
              type: "scatter",
              data: {
                datasets: unique(points, group).map((v, i) => ({
                  label: nice(v),
                  data: points
                    .filter((p) => p[group] === v)
                    .map((p) => ({ x: Number(p.PC1), y: Number(p.PC2) })),
                  backgroundColor: colors[i % 4],
                  pointStyle: i === 4 ? "triangle" : "circle",
                  pointRadius: 5,
                })),
              },
              options: {
                scales: {
                  x: { title: { display: true, text: "PC1" } },
                  y: { title: { display: true, text: "PC2" } },
                },
              },
            }}
          />
          <p>
            K-Means k={m.selected_k} · GMM {m.selected_components} components ·{" "}
            {pct(m.explained_variance_ratio.reduce((a, b) => a + b, 0))}{" "}
            variance explained.
          </p>
        </section>
      </div>
      <p className="footnote">
        Small training groups and track geometry limit cluster stability.
        Clusters describe these scripted sessions.
      </p>
    </>
  );
}
export function Performance() {
  const d = useAPI<Models>("models");
  const [sel, setSel] = useState(""),
    [who, setWho] = useState("All");
  if (!d.data) return <Notice msg={d.error} />;
  const { metrics: m, latency } = d.data,
    name = sel || m.winner,
    raw = m.test[name],
    v = who === "All" ? raw : raw.per_player[who];
  return (
    <>
      <Head
        tag="FROZEN TEST EVALUATION"
        title="Model performance"
        desc="Offline agreement with recorded steering and throttle on held-out sessions."
      />
      <Stats
        items={[
          ["Selected policy", nice(m.winner), "Chosen before test scoring"],
          [
            "Validation joint",
            pct(m.validation[m.winner].selected),
            "Both commands correct",
          ],
          ["Test joint", pct(m.test[m.winner].joint), "Frozen selected policy"],
          [
            "Inference",
            latency[m.winner].toFixed(2) + " ms",
            "Median single-row latency",
          ],
        ]}
      />
      <section className="panel">
        <h2>Policies & baselines</h2>
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                {[
                  "Policy",
                  "Steering acc.",
                  "Macro F1",
                  "Throttle acc.",
                  "Macro F1",
                  "Joint",
                  "Latency",
                ].map((s, i) => (
                  <th key={i}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(m.test)
                .sort((a, b) => b[1].joint - a[1].joint)
                .map(([k, s]) => (
                  <tr key={k}>
                    <td>{nice(k)}</td>
                    <td>{pct(s.steering.accuracy)}</td>
                    <td>{s.steering.macro_f1.toFixed(3)}</td>
                    <td>{pct(s.throttle.accuracy)}</td>
                    <td>{s.throttle.macro_f1.toFixed(3)}</td>
                    <td className="accent">{pct(s.joint)}</td>
                    <td>{latency[k]?.toFixed(2) ?? "—"}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <p>{m.selection}</p>
      </section>
      <div className="filters">
        <Select
          text="Model or baseline"
          values={Object.keys(m.test)}
          value={name}
          set={setSel}
        />
        <Select
          text="Driver"
          values={["All", ...Object.keys(raw.per_player)]}
          value={who}
          set={setWho}
        />
      </div>
      <div className="twocol">
        {(["steering", "throttle"] as const).map((k) => (
          <section className="panel" key={k}>
            <h2>{nice(k)} confusion</h2>
            <table className="matrix">
              <thead>
                <tr>
                  <th>Actual ↓ / predicted →</th>
                  {[-1, 0, 1].map((n) => (
                    <th key={n}>{n}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {v[k].confusion.map((row, i) => (
                  <tr key={i}>
                    <th>{i - 1}</th>
                    {row.map((x, j) => (
                      <td
                        key={j}
                        style={{
                          background: `rgba(235,62,72,${0.06 + (0.66 * x) / Math.max(1, ...v[k].confusion.flat())})`,
                        }}
                      >
                        {x}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ))}
      </div>
    </>
  );
}
export function Tournament() {
  const board = useAPI<Row[]>("tournament");
  const [id, set] = useState("");
  if (!board.data) return <Notice msg={board.error} />;
  const tracks = unique(board.data, "track"),
    track = id || tracks[0],
    rows = board.data.filter((r) => r.track === track),
    done = rows.filter((r) => r.completed === "True");
  return (
    <>
      <Head
        tag="CLOSED-LOOP EVALUATION"
        title="Tournament results"
        desc="One lap per circuit. Independent ghost lanes rank by finish time, then unfinished progress."
      />
      <Select
        text="Circuit classification"
        values={tracks}
        value={track}
        set={set}
      />
      <Stats
        items={[
          ["Finishers", done.length + " / " + rows.length, "One-lap entries"],
          [
            "Fastest lap",
            done[0] ? Number(done[0].seconds).toFixed(2) + " s" : "—",
            nice(done[0]?.model || ""),
          ],
          ["Circuit", nice(track), "30-second deadline"],
        ]}
      />
      <div className="tablewrap panel">
        <table>
          <thead>
            <tr>
              {[
                "Pos",
                "Policy",
                "Profile",
                "Status",
                "Elapsed",
                "Laps",
                "Collisions",
                "Mean px/s",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="accent">{String(i + 1).padStart(2, "0")}</td>
                <td>{nice(r.model)}</td>
                <td>{nice(r.profile)}</td>
                <td>{r.completed === "True" ? "Finished" : "Timed out"}</td>
                <td>{Number(r.seconds).toFixed(2)} s</td>
                <td>{r.laps}</td>
                <td>{r.collisions}</td>
                <td>{Number(r.mean_speed).toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
const stages = [
  [
    "Collection",
    "RaceSession records pre-action observations at 20 Hz before physics applies the command.",
    "game/session.py",
  ],
  [
    "Preprocessing",
    "Validate rows and episode boundaries, align same-row targets and split by whole session.",
    "ml/preprocessing/",
  ],
  [
    "Features",
    "Extract causal sensor and motion inputs for cloning, and retrospective session summaries for clustering.",
    "ml/features/",
  ],
  [
    "Clustering",
    "Use train-only scaling and PCA. Compare K-Means and diagonal Gaussian mixture assignments.",
    "ml/clustering/models.py",
  ],
  [
    "Profiles",
    "Aggregate training behaviour per driver. Personalized training excludes the current session from its own profile.",
    "ml/clustering/profiles.py",
  ],
  [
    "Supervised learning",
    "Fit general and personalized forests and MLPs to nine categorical action pairs. Choose history on validation.",
    "ml/cloning/__main__.py",
  ],
  [
    "Inference",
    "The Python policy consumes live sensors and previous sampled commands. Each decision drives three physics steps.",
    "ml/cloning/policy.py",
  ],
  [
    "Evaluation",
    "Score frozen test predictions and run independent closed-loop races. Report both action agreement and driving outcomes.",
    "ml/tournament/",
  ],
];
export function Architecture() {
  const [step, set] = useState(0);
  return (
    <>
      <Head
        tag="METHODOLOGY"
        title="System architecture"
        desc="Trace a recorded action from the game through training and back onto the circuit."
      />
      <div className="pipeline">
        {stages.map(([n], i) => (
          <button
            key={n}
            className={i === step ? "selected" : ""}
            onClick={() => set(i)}
          >
            <small>{String(i + 1).padStart(2, "0")}</small>
            {n}
            <b>→</b>
          </button>
        ))}
      </div>
      <section className="panel stage">
        <small>
          STAGE {step + 1} / {stages.length}
        </small>
        <h2>{stages[step][0]}</h2>
        <p>{stages[step][1]}</p>
        <code>{stages[step][2]}</code>
      </section>
    </>
  );
}
