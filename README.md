# PlayerClone AI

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

## Synthetic data

To test the ML code before people have recorded enough, scripted drivers with
four styles (careful, aggressive, smooth, erratic) can drive the real game code:

```bash
python -m tools.make_synthetic
```

This writes 40 sessions of 3 minutes to `data/synthetic/pre_action/`, with a
`manifest.json` that names each file's style. The same `--seed` gives the same
files. Player IDs start with `synthetic_player_`. **These are not people:**
never mix them with human recordings or report results on them as human driving.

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

## Older recordings

Recordings made before this version have 17 columns and are in `data/sessions/`.
They were written after the action, on different car physics. To use them:

```bash
python -m tools.convert_legacy
```

This writes `data/legacy_converted/`: each row pairs the car's state with the
action chosen in it (the next old row), the new columns are recomputed from the
car's position, and each track gets its own file. The removed `oval_01` track is
reconstructed from the recordings. Early prototype files, where the car could
drive off the road, are skipped. The files are labelled `post_action_converted`:
analyse them on their own and never mix them with `pre_action` recordings.

## First models

```bash
python -m pip install scikit-learn pandas
python -m experiments.baseline
```

Trains Random Forest and MLP models on the converted human recordings, compares
them with simple baselines, compares personal models across players, and tests
K-Means, GMM and PCA on the synthetic styles. Results go to
`reports/baseline/results.md`.

## Code

| File | Purpose |
|---|---|
| `game/session.py` | Simulation steps, laps, and recording; runs without a screen |
| `game/sensors.py` | Features of the current state, shared by the recorder and future AI drivers |
| `game/track.py`, `game/physics.py` | Road geometry and car movement |
| `game/app.py`, `game/ui.py`, `game/render.py` | Screens and drawing |
| `game/profiles.py`, `game/data_logger.py` | Player profiles and CSV files |
| `tools/check_data.py` | Data checks |
| `tools/make_synthetic.py`, `tools/driver.py` | Synthetic sessions from scripted drivers |
| `tools/convert_legacy.py` | Conversion of the older recordings |
| `experiments/baseline.py` | First models and results |

Run the tests with `python -m unittest discover -s tests`.

The Play font in `game/fonts/` is used under the SIL Open Font License.
