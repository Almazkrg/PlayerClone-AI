"""Publish a complete dataset directory, preserving previous runs."""
from contextlib import contextmanager
import filecmp
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


@contextmanager
def publish_directory(destination):
    destination = Path(destination).resolve()
    real = Path("data/sessions").resolve()
    if destination.is_relative_to(real):
        raise ValueError("Generated outputs must be separate from data/sessions.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        yield staged
        if not destination.exists():
            try:
                staged.rename(destination)
                return
            except OSError:
                if not destination.is_dir():
                    raise
        # Flat artifact directories only. An identical rerun is a no-op.
        files = {p.name for p in staged.iterdir()}
        if destination.is_dir() and files == {p.name for p in destination.iterdir()}:
            if all((destination / f).is_file() and
                   filecmp.cmp(staged / f, destination / f, shallow=False) for f in files):
                return
        raise FileExistsError(f"Output differs or is occupied: {destination}. Use a new directory.")
