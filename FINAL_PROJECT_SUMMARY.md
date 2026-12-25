# PlayerClone AI delivery summary

PlayerClone learns steering and throttle decisions from synthetic kart telemetry and drives against another policy or a keyboard player. Offline evaluation measures agreement with the scripted drivers. Closed-loop races measure what happens when the policy's own actions determine its next observation.

## Data, architecture and leakage checks

| Stage | Verified dimensions and contract | Source |
|---|---|---|
| Acquisition | 24 sessions × 1,200 observations, 30 CSV columns, 4 scripted drivers, 2 tracks, 20 Hz sampling | `game/session.py`, `game/sensors.py`, `game/data_logger.py` |
| Alignment and split | 28,800 same-row pre-action state/action pairs, zero rejected. Train, validation and test each contain 8 unique sessions and 9,600 rows | `ml/preprocessing/` |
| EDA and behaviour | 24 × 25 session table, including 20 behaviour measurements and 5 metadata fields | `ml/eda/`, `ml/features/behaviour.py` |
| Clustering and profiles | 10 retained measurements, 2 PCA axes, 4 profiles × 10 dimensions | `ml/clustering/models.py`, `ml/clustering/profiles.py` |
| Cloning | 28,800 × 32 example table including metadata and targets. Selected general policies use 17 numerical inputs. Personalized policies use 27 | `ml/features/cloning.py`, `ml/cloning/__main__.py`, `ml/cloning/policy.py` |
| Racing and analytics | Three 60 Hz physics steps per 20 Hz decision, independent ghost lanes, frozen-policy inference | `ml/tournament/`, `game/duel.py`, `dashboard.py` |

RaceSession records the sensed state and previous sampled commands before advancing with the current command. Current steering and throttle supply the target only. Episode and segment boundaries constrain history. Clustering uses train medians, correlation screening and standardization. Cloning fits its scaler on training rows. A training session's personalized input averages its player's other training sessions. Held-out sessions and runtime use the saved full-training profile, or the training population mean for an unknown player.

## Models and selection

All experiments use seed 42. K-Means evaluated k=2–5 with 20 starts. Validation silhouette selected k=3 (0.341, training sizes 3/3/2). A diagonal GMM used five starts and covariance regularization 0.1. Validation mean log likelihood selected five components (−3.91), while training BIC favored three. K-Means/GMM assignment ARI was 0.579 on test. Train-fitted PCA explained 54.49% and 32.59% on its first two axes.

Each classifier predicts a categorical joint action with steering and throttle in {−1, 0, +1}. RF uses 32 trees, depth 12 and minimum leaf size 3. MLP uses one hidden layer of 32 units, batches of 128 and an 80-iteration limit. For each model, validation compared inputs with and without previous commands. All four selected history. Both forests attained 64.78% validation joint accuracy. The alphabetical tie-break selected general RF before test scoring.

## Frozen test results

Accuracy and macro F1 are percentages. Similarity is one minus total variation distance between observed and predicted joint-action frequencies.

| Policy | Steering accuracy / F1 | Throttle accuracy / F1 | Joint accuracy | Similarity |
|---|---:|---:|---:|---:|
| General RF | 89.83 / 88.45 | 71.86 / 71.39 | 65.07 | 0.958 |
| Personalized RF | 89.80 / 88.20 | 73.34 / 72.74 | 66.47 | 0.955 |
| General MLP | 88.00 / 86.37 | 69.04 / 68.87 | 61.86 | 0.939 |
| Personalized MLP | 77.79 / 75.43 | 71.61 / 70.81 | 56.91 | 0.943 |
| Training majority | 49.93 / 22.20 | 43.96 / 20.36 | 21.83 | 0.218 |
| Previous command | 68.79 / 67.16 | 64.31 / 63.88 | 45.85 | 0.999 |

Persistence closely matched action frequencies despite missing more than half of joint decisions. Original-run median pipeline latency on this machine was about 0.92 ms for either forest and 0.14 ms for either MLP. The dashboard reads per-player metrics, latency and confusion matrices from local evaluation artifacts.

## Tournament

Each track had ten entries: two general policies and two personalized policies evaluated with four profiles each. All started from the same track-specific pose and had 30 simulated seconds to finish one lap.

| Track | Finished | Fastest entry | Time | Collisions | Timed-out entry |
|---|---:|---|---:|---:|---|
| kart_01 | 9/10 | General MLP | 9.07 s | 1 | Personalized RF, driver 01 |
| oval_02 | 9/10 | Personalized RF, driver 04 | 4.98 s | 1 | General MLP |

The validation-selected general RF finished in 11.42 s and 5.28 s respectively. Full lap, elapsed time, progress, mean absolute speed and collision records are in `data/processed/tournament/leaderboard.csv`.

## Reproduction and launch

From a clean checkout of Margulan, use Python 3.12 and obtain the original external pilot archive. The [README reproduction block](README.md#reproduce-the-synthetic-cloning-experiment) verifies the archive hash, installs dependencies, extracts the pilot and supplies the raw input and split paths. Run its commands in order. The last three pipeline stages are:

```bash
python -m ml.clustering
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml.cloning
python -m ml.tournament
```

From an activated environment, launch the analytics with `python -m streamlit run dashboard.py`, the recording game with `python -m game.main`, or the ghost duel with `python -m game.duel`. In a duel, left/right steer, up accelerates, down brakes or reverses, and Escape exits. The README includes the methodological Mermaid flowchart. Generated telemetry, models and race outputs stay local.

## Verification and limits

The audit checked the session manifest, training scaler means, all 28,800 runtime state vectors, persisted profiles, validation selection and frozen metrics including each player's scores. Automated checks exercised game timing, telemetry, leakage isolation, persistence and inference. All six dashboard sections ran; the displayed test joint accuracies matched the metrics file. The user confirmed dashboard display and desktop game launch. A clean source tree and new virtual environment regenerated the artifacts from the verified archive. Clustering metrics, cloning metrics and the tournament leaderboard matched the original files byte-for-byte. The full suite passed 80 tests and 25 subtests. Mermaid 11 parsed the methodology figure.

Two training sessions per driver provide limited evidence for personalization. Track geometry affects clustering, two selected GMM components have one training session each, and the MLP fits reached their iteration cap. Physical keyboard race completion and generalization to human drivers or unseen tracks have not been validated.


## React and FastAPI demo

The premium React/TypeScript site is built to `frontend/dist` and served by FastAPI at `http://127.0.0.1:8000`. The API reads existing reports and models. Its race WebSocket passes browser controls into the existing Python `Policy`, `Lane`, and `RaceSession`. Each control is held for three 60 Hz physics updates, giving 20 Hz decisions. The browser does not implement its own model predictions or physics.

macOS launch from the repository root: `.venv/bin/python -m pip install -r requirements-web.txt && npm ci --prefix frontend && npm run build --prefix frontend && .venv/bin/python -m backend`.

Windows PowerShell launch: `py -3.12 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt`, `npm.cmd ci --prefix frontend`, `npm.cmd run build --prefix frontend`, and `.\.venv\Scripts\python.exe -m backend`.

Verified pages include overview, telemetry, driver intelligence, model metrics and confusion matrices, live human vs AI, tournament, and architecture. Tests confirmed independent browser race state, live keyboard input, restart, manual finish, telemetry, and post-race comparison. The site and assets operate from localhost without external runtime requests. The Streamlit dashboard and desktop game remain available.
