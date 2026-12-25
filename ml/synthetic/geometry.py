"""Accelerate the game's polygonal route containment queries for headless sampling."""
from functools import cached_property
import math

import numpy as np

from ml.synthetic.legacy_track import Track


class IndexedTrack(Track):
    @cached_property
    def _segments(self):
        points = np.asarray(self.centerline)
        starts = points[:-1]
        directions = np.diff(points, axis=0)
        lengths_squared = np.sum(directions ** 2, axis=1)
        return starts, directions, lengths_squared

    @cached_property
    def _tiles(self):
        return {}

    def _classify_tile(self, tx, ty):
        # Distance to the centerline changes by at most the tile's half diagonal.
        center = np.array([tx * 8 + 4, ty * 8 + 4])
        starts, directions, lengths_squared = self._segments
        offsets = center - starts
        fractions = np.sum(offsets * directions, axis=1) / np.where(lengths_squared, lengths_squared, 1)
        residuals = offsets - np.clip(fractions, 0, 1)[:, None] * directions
        distances = np.linalg.norm(residuals, axis=1)
        radius = self.road_width / 2
        margin = math.hypot(4, 4) + 1e-9
        if distances.min() < radius - margin:
            return True
        if distances.min() > radius + margin:
            return False
        # Only these segments can intersect the road-radius disk of a point in the tile.
        return np.flatnonzero(distances <= radius + margin).tolist()

    def contains(self, x, y):
        if not self.route:
            return super().contains(x, y)
        key = (math.floor(x / 8), math.floor(y / 8))
        if key not in self._tiles:
            self._tiles[key] = self._classify_tile(*key)
        candidates = self._tiles[key]
        if isinstance(candidates, bool):
            return candidates
        for index in candidates:
            ax, ay = self.centerline[index]
            bx, by = self.centerline[index + 1]
            dx, dy = bx - ax, by - ay
            length = dx * dx + dy * dy
            fraction = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / length)) if length else 0
            if math.hypot(x - ax - fraction * dx, y - ay - fraction * dy) <= self.road_width / 2:
                return True
        return False
