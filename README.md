# PlayerClone AI

The first milestone is a small, playable 2D racing environment for collecting
human driving demonstrations. It includes a polished arcade-style interface,
a winding, sandy kart circuit and a selectable oval, keyboard controls,
track-boundary collision, three distance sensors, lap timing, and session-based
CSV telemetry sampled at 20 Hz. It is one racing game with two selectable tracks.

## Run

```bash
python -m pip install -r requirements.txt
python -m game.main
```

Controls:

- `W` / `Up`: accelerate
- `S` / `Down`: brake while moving forward; keep holding at a stop to reverse
- `A` / `Left` and `D` / `Right`: steer
- `1` / `2`: select a track
- `R`: reset the car
- `Esc`: quit

Each run writes a CSV file to `data/sessions/pre_action/` with a unique session
ID. The telemetry schema is defined in `game/data_logger.py`. New recordings
use the `pre_action` format: state and the steering/throttle command are
captured together before the command updates the car physics. The CSV also
includes an `episode_id`, which changes when the car is reset or the track is
changed.

Older 17-column recordings remain in the legacy `post_action` format in
`data/sessions/`. Keep the formats in separate folders when preprocessing:
legacy recordings use `--mode post_action`, and new recordings use
`--mode pre_action`.
`data/samples/pre_action_example.csv` is a small, generated example of the new
schema; it is not human-collected training data.
