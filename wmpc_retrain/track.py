"""wmpc_retrain/track.py -- the Putnam Park raceline, the speed profile, and a model of the planner's local path.

The controller never sees the raceline: it sees the planner's local path, 200 points at 0.02 s steps (path_duration 4 s
/ path_step_time 0.02 s in the PP configs) along the raceline from the car's nearest station, in the ego frame, each
point carrying the published target speed. `Track.local_path` builds that message for a car pose, so the trainer runs
the controller's own curvature and speed-preview code (wmpc_preproc) on the same kind of input.

Stations: the planner's station is s = i * spacing from CSV row 0 (Raceline::calculateSpacing), which the dSPACE logs
record as `s`. The geometry here is a periodic cubic spline in chord length; `planner_s` maps between the two.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

PATH_POINTS = 200      # path_duration / path_step_time
PATH_STEP_T = 0.02     # [s] path_step_time
GRID_DS = 0.25         # [m] resolution of the dense geometry grid


@dataclass
class Pose:
    """A car pose in the track's ENU frame."""
    X: float     # [m]
    Y: float     # [m]
    yaw: float   # [rad] counter-clockwise from +X


class Profile:
    """A published speed profile v(s) over the planner station, periodic in the lap length."""

    def __init__(self, s_planner: np.ndarray, v: np.ndarray, length: float, name: str = ""):
        """Args:
            s_planner: stations [m] (planner frame), increasing, inside [0, length).
            v: target speed at each station [m/s].
            length: lap length in the planner frame [m].
            name: label for logs.
        """
        o = np.argsort(s_planner)
        self.s, self.v, self.length, self.name = np.asarray(s_planner)[o], np.asarray(v)[o], float(length), name

    def __call__(self, s_planner) -> np.ndarray:
        """Returns: v [m/s] at the given planner stations (periodic linear interpolation)."""
        return np.interp(np.mod(s_planner, self.length), self.s, self.v, period=self.length)

    def scaled(self, k: float, cap: Optional[float] = None) -> "Profile":
        """Returns: a copy with every speed times k and, if cap is given, capped at cap [m/s]."""
        v = self.v * k
        if cap is not None:
            v = np.minimum(v, cap)
        return Profile(self.s.copy(), v, self.length, f"{self.name}x{k:.3f}" + (f"cap{cap:.1f}" if cap else ""))

    @classmethod
    def from_csv(cls, path: str) -> "Profile":
        """Reads a profile written by `to_csv` (columns s_planner, v_ref; first line `# length <m>`)."""
        with open(path) as f:
            length = float(f.readline().split()[2])
        d = pd.read_csv(path, comment="#")
        return cls(d.s_planner.values, d.v_ref.values, length, Path(path).stem)

    def to_csv(self, path: str, source: str):
        """Writes the profile with its lap length and a provenance line."""
        with open(path, "w") as f:
            f.write(f"# length {self.length:.6f}\n# source {source}\n")
            pd.DataFrame({"s_planner": self.s, "v_ref": self.v}).to_csv(f, index=False)


class Track:
    """Closed raceline geometry from a stack raceline CSV (x, y, v columns)."""

    def __init__(self, csv_path: str):
        """Args:
            csv_path: raceline CSV (no header; x [m], y [m], v [m/s] columns; the lap closes back to row 0).
        """
        d = pd.read_csv(csv_path, header=None).values
        self.csv_path = str(csv_path)
        xy = d[:, :2].astype(float)
        self.csv_v = d[:, 2].astype(float)
        if np.all(np.abs(xy[0] - xy[-1]) < 1e-6):      # already closed (Raceline::loadFromCSV appends otherwise)
            xy, self.csv_v = xy[:-1], self.csv_v[:-1]
        closed = np.vstack([xy, xy[:1]])
        chord = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))))
        self.length = float(chord[-1])
        self.n_rows = len(xy)
        # planner frame: s = i * spacing; calculateSpacing averages the chord over the closed lap
        self.spacing = self.length / self.n_rows
        self._chord_rows = chord                       # chord station of rows 0..n (row n = row 0 closed)
        self._planner_rows = np.arange(self.n_rows + 1) * self.spacing
        self.sx = CubicSpline(chord, closed[:, 0], bc_type="periodic")
        self.sy = CubicSpline(chord, closed[:, 1], bc_type="periodic")
        self.grid_s = np.arange(0.0, self.length, GRID_DS)
        self.grid_x, self.grid_y = self.sx(self.grid_s), self.sy(self.grid_s)
        dx, dy = self.sx(self.grid_s, 1), self.sy(self.grid_s, 1)
        self.grid_h = np.unwrap(np.arctan2(dy, dx))
        ddx, ddy = self.sx(self.grid_s, 2), self.sy(self.grid_s, 2)
        self.grid_k = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
        self._last_i: Optional[int] = None

    # ── stations ────────────────────────────────────────────────────────────────────────
    def planner_s(self, s_chord) -> np.ndarray:
        """Returns: planner-frame station [m] for chord stations [m]."""
        return np.interp(np.mod(s_chord, self.length), self._chord_rows, self._planner_rows)

    def chord_s(self, s_planner) -> np.ndarray:
        """Returns: chord station [m] for planner-frame stations [m]."""
        return np.interp(np.mod(s_planner, self.length), self._planner_rows, self._chord_rows)

    def heading(self, s) -> np.ndarray:
        """Returns: raceline heading [rad] at chord stations s."""
        return np.arctan2(self.sy(np.mod(s, self.length), 1), self.sx(np.mod(s, self.length), 1))

    def curvature(self, s) -> np.ndarray:
        """Returns: raceline curvature [1/m] (left positive) at chord stations s."""
        return np.interp(np.mod(s, self.length), self.grid_s, self.grid_k, period=self.length)

    # ── projection ──────────────────────────────────────────────────────────────────────
    def project(self, X: float, Y: float, window_m: float = 30.0):
        """Nearest raceline station of a point, searched near the previous result.

        Args:
            X, Y: point [m].
            window_m: half width of the local search [m]; the whole lap is searched on the first call.
        Returns:
            (s chord station [m], signed lateral offset [m], left of the raceline positive).
        """
        n = len(self.grid_s)
        if self._last_i is None:
            idx = np.arange(n)
        else:
            w = int(window_m / GRID_DS)
            idx = np.arange(self._last_i - w, self._last_i + w + 1) % n
        d2 = (self.grid_x[idx] - X) ** 2 + (self.grid_y[idx] - Y) ** 2
        i = int(idx[int(np.argmin(d2))])
        self._last_i = i
        # refine on the segment to the better neighbour
        s0 = self.grid_s[i]
        tx, ty = np.cos(self.grid_h[i]), np.sin(self.grid_h[i])
        ex, ey = X - self.grid_x[i], Y - self.grid_y[i]
        ds = ex * tx + ey * ty
        s = (s0 + ds) % self.length
        px, py = float(self.sx(s)), float(self.sy(s))
        h = float(self.heading(s))
        lat = -(X - px) * np.sin(h) + (Y - py) * np.cos(h)
        return float(s), float(lat)

    def reset_projection(self):
        """Forgets the previous projection (next call searches the whole lap)."""
        self._last_i = None

    # ── the planner's local path ────────────────────────────────────────────────────────
    def local_path(self, pose: Pose, s_near: float, profile: Profile):
        """The local path the planner would publish for this pose (offset d = 0, single car).

        Points are PATH_POINTS stations from the nearest station, each PATH_STEP_T apart in time at the published
        speed (s_{k+1} = s_k + v(s_k) dt), in the ego frame (x forward, y left), with the heading relative to the ego
        heading and the published speed.

        Args:
            pose: the car's pose.
            s_near: its nearest chord station [m].
            profile: the published speed profile (planner stations).
        Returns:
            (x, y, heading, velocity) arrays, as wmpc_preproc.LocalPath fields.
        """
        s = np.empty(PATH_POINTS)
        v = np.empty(PATH_POINTS)
        s[0] = s_near
        for k in range(PATH_POINTS):
            v[k] = profile(self.planner_s(s[k]))
            if k + 1 < PATH_POINTS:
                s[k + 1] = s[k] + v[k] * PATH_STEP_T
        sm = np.mod(s, self.length)
        gx, gy = self.sx(sm), self.sy(sm)
        c, si = np.cos(pose.yaw), np.sin(pose.yaw)
        dx, dy = gx - pose.X, gy - pose.Y
        x = c * dx + si * dy
        y = -si * dx + c * dy
        h = np.arctan2(np.sin(self.heading(sm) - pose.yaw), np.cos(self.heading(sm) - pose.yaw))
        return x, y, h, v

    def arrival_table(self, profile: Profile):
        """Time of arrival along two laps at the profile's speeds, for `local_path_fast`.

        Args:
            profile: published speed profile.
        Returns:
            (s grid over two laps [m], arrival time [s]) with t(0) = 0.
        """
        s2 = np.concatenate([self.grid_s, self.grid_s + self.length, [2.0 * self.length]])
        v2 = np.maximum(profile(self.planner_s(s2)), 1.0)
        dt = np.diff(s2) * 0.5 * (1.0 / v2[1:] + 1.0 / v2[:-1])
        return s2, np.concatenate(([0.0], np.cumsum(dt)))

    def local_path_fast(self, pose: Pose, s_near: float, profile: Profile, table, heading_lead: float = 0.0):
        """`local_path` with stations from the profile's arrival time (exact integral instead of the planner's
        explicit step; the two differ by centimetres over the 4 s path).

        Args:
            pose, s_near, profile: as local_path (pose = the localization's reported pose).
            table: arrival_table(profile).
            heading_lead: the path heading at station s is the raceline tangent at s + heading_lead [m]. The planner's
                heading of row i is the direction of segment i -> i+1 (Raceline::loadFromCSV), i.e. the tangent half
                a spacing ahead (~1.0 m on the PP racelines).
        Returns:
            (x, y, heading, velocity) arrays.
        """
        s2, t2 = table
        s0 = s_near % self.length
        t0 = np.interp(s0, s2, t2)
        s = np.interp(t0 + PATH_STEP_T * np.arange(PATH_POINTS), t2, s2)
        sm = np.mod(s, self.length)
        v = profile(self.planner_s(sm))
        gx, gy = self.sx(sm), self.sy(sm)
        c, si = np.cos(pose.yaw), np.sin(pose.yaw)
        dx, dy = gx - pose.X, gy - pose.Y
        x = c * dx + si * dy
        y = -si * dx + c * dy
        sh = np.mod(sm + heading_lead, self.length)
        hd = np.interp(sh, self.grid_s, self.grid_h) - pose.yaw
        h = np.arctan2(np.sin(hd), np.cos(hd))
        return x, y, h, v

    def pose_at(self, s: float, lateral: float = 0.0, dpsi: float = 0.0) -> Pose:
        """Returns: the pose at chord station s, offset `lateral` [m] left, heading `dpsi` [rad] left of the path."""
        h = float(self.heading(s))
        return Pose(float(self.sx(s % self.length)) - lateral * np.sin(h),
                    float(self.sy(s % self.length)) + lateral * np.cos(h), h + dpsi)
