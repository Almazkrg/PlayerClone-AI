# PlayerClone AI

## React race lab

The React/TypeScript website and FastAPI server run alongside the Streamlit dashboard and desktop game. The production demo uses one local server. After setup, it serves all artwork, fonts, charts, analytics and live racing offline. Data and learned behaviour come from synthetic drivers. Real human imitation has not been validated.

**Prerequisites.** Use Python 3.12 and Node.js 22.12+ with npm. Run the following from the repository root. If using the existing project environment, skip virtual environment creation. Keep the original local artifacts in place. For a fresh checkout, follow [Reproduce the synthetic cloning experiment](#reproduce-the-synthetic-cloning-experiment) first. Its shell commands can also run in Git Bash on Windows with the Windows environment activated.

**macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
npm ci --prefix frontend
npm run build --prefix frontend
.venv/bin/python -m backend
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
.\.venv\Scripts\python.exe -m backend
```

Open **http://127.0.0.1:8000**. On later launches, run just the last command. Restart the server after the first build if it was already running. Press Ctrl+C to stop it.

In **Human vs AI**, choose a circuit, an opponent and, for a personalized opponent, a training profile. Start the race and steer with **← / →**, accelerate with **↑** and brake or reverse with **↓**. Touch controls are also available. The Python server advances independent ghost lanes in three fixed 60 Hz steps per 20 Hz decision. Cars do not collide with each other. Each lane ends on its first lap or at the shared 30-second deadline. **Restart** creates a fresh race and **Finish** displays the current comparison. Browser results last for the current race view. The desktop duel continues to support saving results.

Read-only analytics are under `/api/{dataset,drivers,models,tournament,circuits}`, with a bounded training trace at `/api/trace/{session_id}`. Local WebSocket `/ws/race` accepts track, policy and optional profile selection, followed by bounded integer controls. The server uses trusted local model artifacts. It defaults to loopback.

**Verification.** `npm run check --prefix frontend` runs the TypeScript check. The production build also runs this check. Install `pytest httpx` in the project environment for API integration tests, then run `python -m pytest -q`. Tests using trained policies need the local artifacts. For the complete suite install the original game and ML dependencies too. The other launch commands remain `python -m streamlit run dashboard.py` and `python -m game.duel`.


A 2D racing game that records how people drive, so that machine-learning models
can learn each player's style. The game has player profiles, two tracks, lap
timing, and CSV telemetry at exactly 20 rows per second.

## Run

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python -m game.main
```

Create a player, choose a track, and press Enter. Recording starts with the
first press of the gas or brake.

| Key | Action |
|---|---|
| `W` / `Up` | Accelerate |
| `S` / `Down` | Brake; hold after stopping to reverse |
| `A` `D` / `Left` `Right` | Steer |
| `R` | Back to the start line |
| `Esc` | Pause, continue, or finish and save |

The driving keys work with any keyboard layout. Cars turn tightly at low speed
and wide at high speed, so corners need braking.

## Recording data

- One file is one player on one track: `data/sessions/pre_action/<session_id>.csv`.
- Always choose the same player profile for the same person.
- Record several separate sessions per player and track. Models should be tested
  on whole sessions they have not seen, not on random rows.
- Recording stops while the game is paused, out of focus, or the car is parked.

Check the files before training:

```bash
python -m tools.check_data
```

It reports damaged or mixed files, irregular timing, data from a changed track,
and how many minutes and laps each player has.

Recordings and player names stay on your computer; Git ignores them.

## Telemetry

Each row holds the state of the car and the command chosen in that state. The
row is written before the command moves the car, so no feature contains the
result of the action to be predicted. For every signed value, positive means
right and negative means left. Distances are in pixels, angles in radians, and
times in seconds.

| Column | Meaning |
|---|---|
| `player_id`, `session_id`, `track_id` | Who drove, in which file, on which track |
| `episode_id` | Changes after each return to the start line |
| `telemetry_format` | Always `pre_action` |
| `timestamp` | Driving time since the session began; pauses are not counted |
| `position_x`, `position_y`, `heading_angle` | Position and direction on the screen |
| `speed` | px/s; negative in reverse |
| `acceleration` | Average change of speed since the previous row, px/s² |
| `sensor_left`, `sensor_front_left`, `sensor_front`, `sensor_front_right`, `sensor_right` | Distance to the edge of the road at -90°, -45°, 0°, 45°, and 90°, up to 300 |
| `track_curvature` | Bend of the road here, 1/px |
| `track_progress` | Share of the lap, 0 to 1 |
| `distance_from_center` | Distance from the middle of the road |
| `heading_error` | Angle between the car and the road |
| `previous_action`, `previous_steering`, `previous_throttle` | Command in the previous row |
| `lap_number`, `lap_time` | Current lap in this episode and its running time |
| `collision` | 1 if the car touched a wall since the previous row |
| `collision_event` | 1 only when a new contact begins |
| `reset_event` | 1 on the first row after a return to the start line |
| **`steering`** | **Target:** -1 left, 0 straight, 1 right |
| **`throttle`** | **Target:** -1 brake or reverse, 0 coast, 1 accelerate |

People hold keys for many rows, so the previous command and `acceleration`
nearly give the answer away. Compare models with and without them: a model that
only repeats the last command scores well but cannot drive.

`data/samples/pre_action_example.csv` is a short example made by a scripted
driver. It is not human data.

Recordings made before this version have 17 columns and are in `data/sessions/`.
They were written after the action, on different car physics. Do not train on
them together with new recordings.

## Code

| File | Purpose |
|---|---|
| `game/session.py` | Simulation steps, laps, and recording; runs without a screen |
| `game/sensors.py` | Features of the current state, shared by the recorder and future AI drivers |
| `game/track.py`, `game/physics.py` | Road geometry and car movement |
| `game/app.py`, `game/ui.py`, `game/render.py` | Screens and drawing |
| `game/profiles.py`, `game/data_logger.py` | Player profiles and CSV files |
| `tools/check_data.py` | Data checks |

Run the tests with `python -m unittest discover -s tests`.

The Play font in `game/fonts/` is used under the SIL Open Font License.

## Reproduce the synthetic cloning experiment

Run from the repository root using Python 3.12. Obtain the external `PlayerClone_pre_action_synthetic.zip` from the dataset provider and place it in `~/Downloads/`. The pilot was generated with seed 42 by ScriptedDriver, RaceSession and DataLogger at game commit `e705bae557f2dcf07aa2e168ee9cce4ace650bc4`. Its manifest records per-session SHA-256 checksums. Use the original archive to reproduce the reported split: replaying the included generator assigns fresh UUIDs. Four scripted drivers and two tracks give only eight training sessions. Cluster assignments are sensitive to individual sessions and track geometry. Human imitation has not been validated.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-ml.txt -r requirements-dashboard.txt
mkdir -p data/local/dataset
cp -n ~/Downloads/PlayerClone_pre_action_synthetic.zip data/local/
python -c 'from pathlib import Path; import hashlib,sys; p=Path("data/local/PlayerClone_pre_action_synthetic.zip"); sys.exit(0 if hashlib.sha256(p.read_bytes()).hexdigest()=="e6ebff38e23b412d0f38ef144ba4e57f0c62f54cce2628fe85e89f00a2c65568" else "Unexpected pilot archive checksum")' || exit 1
unzip -n data/local/PlayerClone_pre_action_synthetic.zip -d data/local/dataset
raw=data/local/dataset/pilot_pre_action
python -m ml.preprocessing --input "$raw" --output data/local/phase2 --source synthetic --mode pre_action
python -m ml.eda --raw "$raw" --processed data/local/phase2 --output data/local/eda --source synthetic --mode pre_action
python -m ml.features --raw "$raw" --processed data/local/phase2 --source synthetic --mode pre_action
python -m ml.clustering
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml.cloning
python -m ml.tournament
python -m streamlit run dashboard.py
```

Start a desktop ghost duel from a second activated terminal with `python -m game.duel`. Use the arrow keys. To choose an opponent, pass e.g. `--model personalized_rf --profile synthetic_driver_02 --track oval_02`. Each lane ends after one lap or 30 simulated seconds. Escape exits without saving. Completed duel summaries appear under `data/local/duels/`. The original recording game still starts with `python -m game.main`.

```mermaid
flowchart TD
    A[Synthetic pre-action sessions] --> B[Fixed train / validation / test session splits]
    B --> C[Causal state and joint action labels]
    B --> D[Session behaviour features]
    D --> E[Train scaling, clustering, PCA and profiles]
    C --> F[Train general and personalized RF and MLP]
    E -->|Other training sessions supply each training profile| F
    F --> G[Validation joint accuracy selects action-history variant and policy]
    G --> H[Frozen test predictions and baselines]
    G --> I[20 Hz policy / 60 Hz RaceSession]
    I --> J[Headless tournaments and desktop ghost duels]
    H --> K[Streamlit analytics]
    J --> K
```

Each classifier predicts one of nine steering/throttle combinations. Random forests use 32 trees, depth 12 and minimum leaf size 3. MLPs use one 32-unit layer and at most 80 iterations. Both use seed 42 and a train-only StandardScaler. Each family and personalization setting competes with and without previous commands. Highest validation joint accuracy wins, with ties resolved by preferring no history, then alphabetical model name. All four frozen configurations receive the same held-out evaluation.

Personalized training excludes the current session when averaging the player's behaviour. Players with no other training session use the other training sessions' mean. Validation, testing and gameplay use saved full-training profiles, with a population fallback for unknown IDs. Action-distribution similarity is one minus total variation distance over the nine action pairs. It measures frequency agreement independently of timing. Confusion matrices use actual rows, predicted columns and the order −1, 0, +1. Latency measures median single-row pipeline prediction over 100 test rows and is machine dependent.

The ignored `data/processed/cloning/synthetic/pre_action/` directory contains models and evaluation JSON. The adjacent latency JSON is timed separately. The tournament compares all four models on both tracks, running each personalized model with all four profiles, and publishes `data/processed/tournament/leaderboard.csv`. Racing uses the same causal extractor and physics as recording. Offline test accuracy and closed-loop lap completion measure different outcomes.

Run tests with `SDL_VIDEODRIVER=dummy MPLBACKEND=Agg python -m pytest -q` (install pytest if needed). Run the pipeline twice with identical inputs to verify deterministic publications. Outputs are local; model files should be loaded only from a trusted run.
