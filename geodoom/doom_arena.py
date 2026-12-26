#!/usr/bin/env python3
# GeoDoom -- play a 2.5D raycasting game on your own map data
# doom_arena.py -- standalone raycast engine
#
# Copyright (C) 2026 T Alwyn-Clark
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, see <https://www.gnu.org/licenses/>.
"""
doom_arena.py -- GeoDoom standalone 2.5D raycast FPS
====
A playable slice in the spirit of jordansavant/doomengine.python:
a 2.5D world of wall segments ("linedefs"), rendered with one ray per
screen column, plus billboard sprites, one enemy type and one weapon.

GeoDoom is an independent, unofficial project. It is not affiliated with
or endorsed by id Software or ZeniMax Media, and uses none of Doom's
code, art or data. "Doom" is a trademark of id Software LLC / ZeniMax
Media.

Requirements:  pip install pygame numpy
Run:           python doom_arena.py                    (built-in arena)
               python doom_arena.py maze.geojson             (map exported from QGIS)
               python doom_arena.py maze.geojson --cell 2    (2 ground units per world unit)
               python doom_arena.py maze.geojson --cell auto (fit map to ~40 world units)
               ... --log run.log                    (where to write the engine log)

Controls
----
  W A S D          move                 Mouse / Left-Right arrows   turn
  Left click       fire (hold ok)       Esc                    pause (releases mouse)
  Shift            run                  R                    restart after death
  Enter / click    start                Q                    quit to title (paused)

Map <-> GIS seam
----
The world is a list of wall segments ("linedefs": ax ay bx by material)
consumed by the raycaster. Two sources build that list:

  1. The ASCII grid in MAP (quick testbed). At load time every solid
     cell's exposed edge becomes a wall segment. The letter chooses the
     material/texture:  # brick   X tech   Z slate
                    P player  S spawn  A ammo  H health

  2. A GeoJSON file exported from QGIS -- the GeoDoom pipeline:
     right-click layer -> Export -> Save Features As -> GeoJSON, then
     `python doom_arena.py maze.geojson`.  load_geojson_map() below is
     the whole converter:
       polygons / linestrings -> wall segments
                    (property "material": brick|tech|slate)
       points                 -> player start / enemy spawns / pickups
                    (property "type": player|spawn|ammo|health)
     Coordinates are scaled by --cell ground units per world unit (any
     coordinate set inside +/-180, +/-90 is read as lon/lat and projected
     to local metres first -- so a projected LOCAL GRID must be shifted
     out of that window, which the GeoDoom QGIS plugin does by +10000;
     --cell auto fits the map to ~40 world units) and an outer bounding
     wall is added automatically. Sector heights are not carried yet.

Performance and diagnostics
----
Collision, line-of-sight and spawn placement only test wall segments
near the point or ray (bbox queries against the SegmentGrid spatial
index built at load), so per-frame cost does not explode with map size.
That grid is the main engine optimisation: without it each of the ~20
local queries per frame scanned every wall segment, which is what made
city-scale maps crawl. Dense GIS input is decimated toward a SEG_BUDGET
of wall segments; rings smaller than the decimation scale are dropped
and counted. Everything the engine does is written to the log file
(--log, default doom_arena.log beside this script) AND printed, with
flush on every line, so a hang or crash always leaves evidence of the
last stage. The window shows a LOADING screen with the current stage
while the map is being built.
"""

import json
import math
import os
import random
import sys
import time
import traceback

import numpy as np
import pygame

# ---- config
WIN_W, WIN_H = 1200, 675          # window (exactly 3x the internal buffer)
RES_W, RES_H = 400, 225           # internal render buffer (chunky, Doom-ish)
FOV = math.radians(70)
FOCAL = (RES_W / 2) / math.tan(FOV / 2)
WALL_H = 1.0                    # wall height in world units (1 cell = 1.0)
EYE_Z = 0.5                    # eye height
PLAYER_R = 0.22
TEX = 64                    # texture size in pixels
CELL = 7                    # minimap pixels per map cell
FPS = 60
SR = 22050
Z_FAR = 1e9
CHUNK = 1024                    # segments per vectorised raycast chunk
CULL_MARGIN = 0.5                 # world units of slack in the view-cone cull
GRID_DIV = 96                   # spatial-index cells per world side
GRID_MAX_CELLS = 4096           # cells one segment may span before the always-check list
SEG_BUDGET = 400_000              # wall segments before decimation cuts harder
MAX_SPAWNS = 300                  # enemy spawn points kept from huge exports
MAX_PICKUPS = 800                 # pickups kept (nearest the player start)

MAT = {"#": 0, "X": 1, "Z": 2}    # solid map chars -> material id

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "doom_arena.log")
_LOG_START = time.time()


def log(msg):
    """Append a timestamped line to the engine log (always flushed)."""
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write("[%8.2fs] %s\n" % (time.time() - _LOG_START, msg))
    except OSError:   # nosec B110 - logging must never break the game
        pass


MAP = [
    "####",
    "#.S....S.#",
    "#..XXXX....XXXX..#",
    "#..XXXX....XXXX..#",
    "#....#",
    "#....ZZZZ....ZZZZ....#",
    "#....Z....Z....#",
    "#....Z...P....Z....#",
    "#....ZZZZ....ZZZZ....#",
    "#....#",
    "#..XXXX....XXXX..#",
    "#..XXXX....XXXX..#",
    "#....#",
    "#...S....S...#",
    "#.A....H.#",
    "####",
]


# ---- GIS data seam
# GeoJSON -> engine world. This is the bridge from QGIS and the
# GeoDoom plugin: polygons/linestrings become wall segments,
# points become player start / enemy spawns / pickups.
MATERIALS = {"brick": 0, "#": 0, "tech": 1, "X": 1, "slate": 2, "Z": 2}


def _iter_lines(geom):
    """Yield (coords, is_ring) for every line/ring in a GeoJSON geometry."""
    if not isinstance(geom, dict):
        return
    t, c = geom.get("type"), geom.get("coordinates")
    if not t or not isinstance(c, (list, tuple)):
        return
    if t == "Polygon":
        for ring in c:
            yield ring, True
    elif t == "MultiPolygon":
        for poly in c:
            for ring in poly:
                yield ring, True
    elif t == "LineString":
        yield c, False
    elif t == "MultiLineString":
        for line in c:
            yield line, False


def _iter_points(geom):
    """Yield coordinates of every point in a GeoJSON geometry."""
    if not isinstance(geom, dict):
        return
    t, c = geom.get("type"), geom.get("coordinates")
    if not t or not isinstance(c, (list, tuple)):
        return
    if t == "Point":
        yield c
    elif t == "MultiPoint":
        for pt in c:
            yield pt


def _material_of(props):
    """Feature attribute -> material id (0 brick, 1 tech, 2 slate)."""
    v = (props or {}).get("material", (props or {}).get("mat", 0))
    if isinstance(v, str):
        return MATERIALS.get(v.strip().lower(), 0)
    try:
        return max(0, min(2, int(v)))
    except (TypeError, ValueError):
        return 0


def _decimate(pts, tol):
    """Drop vertices closer than `tol` to the previous kept one (keeps ends)."""
    if tol <= 0 or len(pts) < 3:
        return pts
    keep = [pts[0]]
    for p in pts[1:-1]:
        if (p[0] - keep[-1][0]) ** 2 + (p[1] - keep[-1][1]) ** 2 >= tol * tol:
            keep.append(p)
    keep.append(pts[-1])
    return keep

def load_geojson_map(path, cell=1.0, margin=1.5, auto_bound=True, simplify=0.1):
    """Convert QGIS-exported GeoJSON into the engine's world description.

    `path` may be a filename or an already-parsed GeoJSON dict (handy when
    a QGIS plugin calls this directly). Returns dict with:
    segments [(ax, ay, bx, by, material)], player_start (x, y) or None,
    spawns [(x, y)], pickups [(x, y, kind)], size (w, h) in world units,
    cell (the scale actually used), name, vertices, simplify, dropped
    (zero-length segments), rings_dropped (rings smaller than the
    decimation scale), malformed (features whose geometry could not be
    read and were skipped).

    1 world unit = `cell` ground units (project metres for a geographic
    project, map units for a projected one -- the same units the QGIS
    plugin measures with QgsDistanceArea).  Pass cell=None or <= 0 for
    auto-fit: the map then spans ~40 world units.  Lon/lat data is
    projected to local metres first (equirectangular -- accurate at maze
    scale).  Y is flipped so map north is up on the minimap.  A bounding
    wall is added around the data unless auto_bound is False.  Vertices
    closer than `simplify` world units are merged, and for very dense
    input the tolerance is raised automatically toward SEG_BUDGET wall
    segments (rings that collapse below 4 points are dropped).  All heavy
    maths runs on numpy arrays.  One unreadable feature is skipped and
    counted; it never kills the load.
    """
    if isinstance(path, dict):
        gj = path
    else:
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    if not isinstance(gj, dict):
        raise ValueError("%s is not a GeoJSON object" % (path,))
    if cell is not None and (not isinstance(cell, (int, float))
                             or not math.isfinite(cell) or cell <= 0):
        cell = None                    # NaN/0/negative means auto-fit
    if gj.get("type") == "FeatureCollection":
        feats = gj.get("features") or []
    elif gj.get("type") == "Feature":
        feats = [gj]
    else:                    # bare geometry
        feats = [{"geometry": gj, "properties": {}}]

    line_arrs, line_meta = [], []           # (N,2) arrays + (is_ring, material)
    pt_arrs, pt_meta = [], []               # (1,2) arrays + role string
    malformed = 0
    for feat in feats:
        try:
            if not isinstance(feat, dict):
                raise ValueError("feature is not an object")
            geom, props = feat.get("geometry"), feat.get("properties") or {}
            if not isinstance(props, dict):
                props = {}
            m = _material_of(props)
            for coords, is_ring in _iter_lines(geom):
                arr = np.array([(c[0], c[1]) for c in coords if len(c) >= 2],
                        dtype=np.float64)
                if len(arr) >= 2:
                    line_arrs.append(arr)
                    line_meta.append((is_ring, m))
            for c in _iter_points(geom):
                if len(c) >= 2:
                    pt_arrs.append(np.array([[c[0], c[1]]], dtype=np.float64))
                    pt_meta.append(str(props.get("type", props.get("kind", "spawn")))
                        .lower().strip())
        except (TypeError, ValueError, IndexError, OverflowError):
            malformed += 1             # one bad feature must not kill the load
    if not line_arrs and not pt_arrs:
        raise ValueError("no polygon/line/point geometry found in %s" % path)

    everything = line_arrs + pt_arrs
    all_raw = np.vstack(everything)
    geographic = bool(np.abs(all_raw[:, 0]).max() <= 180.0 and
                    np.abs(all_raw[:, 1]).max() <= 90.0)
    if geographic:
        lon0 = float(all_raw[:, 0].mean())
        lat0 = float(all_raw[:, 1].mean())
        kx = 111320.0 * math.cos(math.radians(lat0))
        ky = 110574.0

        def to_m(arr):
            out = arr.copy()
            out[:, 0] = (arr[:, 0] - lon0) * kx
            out[:, 1] = (arr[:, 1] - lat0) * ky
            return out
    else:
        def to_m(arr):
            return arr

    m_arrs = [to_m(a) for a in everything]
    del all_raw
    all_m = np.vstack(m_arrs)
    ext_x = float(all_m[:, 0].max() - all_m[:, 0].min())
    ext_y = float(all_m[:, 1].max() - all_m[:, 1].min())
    if cell is None or cell <= 0:           # --cell auto
        cell = max(ext_x, ext_y, 1e-9) / 40.0
    us = all_m[:, 0] / cell
    vs = all_m[:, 1] / cell
    u_min, u_max = float(us.min()), float(us.max())
    v_min, v_max = float(vs.min()), float(vs.max())
    del all_m, us, vs
    w = (u_max - u_min) + 2.0 * margin
    h = (v_max - v_min) + 2.0 * margin

    def to_world(arr_m):
        out = np.empty_like(arr_m)
        out[:, 0] = arr_m[:, 0] / cell - u_min + margin
        out[:, 1] = v_max - arr_m[:, 1] / cell + margin
        return out

    total_pts = int(sum(len(a) for a in line_arrs))
    if total_pts > SEG_BUDGET:              # dense GIS input: cut harder
        simplify = min(simplify * (total_pts / SEG_BUDGET), max(w, h) / 8.0)

    segs, dropped, rings_dropped = [], 0, 0
    for arr_m, (is_ring, m) in zip(m_arrs[:len(line_arrs)], line_meta):
        pts_arr = to_world(arr_m)
        pts = [(float(a), float(b)) for a, b in pts_arr]
        if is_ring and (abs(pts[0][0] - pts[-1][0]) > 1e-9 or
                    abs(pts[0][1] - pts[-1][1]) > 1e-9):
            pts.append(pts[0])              # close malformed rings
        if len(pts) < 4:
            simple = pts                    # never decimate a minimal ring
        else:
            simple = _decimate(pts, simplify)
            if is_ring and len(simple) < 4:
                rings_dropped += 1          # smaller than the decimation scale
                continue
        sarr = np.array(simple, dtype=np.float64)
        a, b = sarr[:-1], sarr[1:]
        good = ((np.abs(a[:, 0] - b[:, 0]) > 1e-9) |
                (np.abs(a[:, 1] - b[:, 1]) > 1e-9))
        dropped += int((~good).sum())
        ag, bg = a[good], b[good]
        if len(ag):
            rows = np.hstack([ag, bg,
                    np.full((len(ag), 1), float(m))]).tolist()
            segs.extend(tuple(r) for r in rows)

    player_start, spawns, pickups = None, [], []
    for arr_m, role in zip(m_arrs[len(line_arrs):], pt_meta):
        wpt = to_world(arr_m)[0]
        wx, wy = float(wpt[0]), float(wpt[1])
        if role in ("player", "start", "player_start") and player_start is None:
            player_start = (wx, wy)
        elif role == "ammo":
            pickups.append((wx, wy, "ammo"))
        elif role in ("health", "medkit", "healthkit"):
            pickups.append((wx, wy, "health"))
        else:
            spawns.append((wx, wy))

    if auto_bound:
        segs += [(0.0, 0.0, w, 0.0, 0), (w, 0.0, w, h, 0),
                 (w, h, 0.0, h, 0), (0.0, h, 0.0, 0.0, 0)]
    name = (path.replace("\\", "/").split("/")[-1]
            if isinstance(path, str) else "geojson layer")
    return {"segments": segs, "player_start": player_start,
            "spawns": spawns, "pickups": pickups, "size": (w, h),
            "cell": cell, "name": name, "dropped": dropped,
            "rings_dropped": rings_dropped, "simplify": simplify,
            "vertices": total_pts, "features": len(feats),
            "malformed": malformed}


def parse_args(argv):
    """CLI: python doom_arena.py [map.geojson] [--cell N|auto] [--log PATH]

    Raises ValueError with a human-readable message on bad input, so a
    typo can never reach the map loader.
    """
    map_path, cell, log_path = None, 1.0, None
    args = list(argv)
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--cell" and i + 1 < len(args):
            v = args[i + 1].strip().lower()
            if v == "auto":
                cell = None
            else:
                try:
                    cell = float(v)
                except ValueError:
                    raise ValueError(
                        "--cell wants a number or 'auto', got %r" % args[i + 1]
                    ) from None
                if not math.isfinite(cell) or cell <= 0:
                    raise ValueError(
                        "--cell must be > 0 and finite, got %r" % args[i + 1])
            i += 2
        elif tok == "--log" and i + 1 < len(args):
            log_path = args[i + 1]
            i += 2
        elif tok.startswith("-"):
            raise ValueError(
                "unknown option %r (supported: --cell N|auto, --log PATH)" % tok)
        else:
            if map_path is not None:
                raise ValueError("two map files given: %r and %r" % (map_path, tok))
            map_path = tok
            i += 1
    return map_path, cell, log_path


# ---- textures
def _tex_brick(rng):
    a = np.zeros((TEX, TEX, 3), dtype=np.int16)
    a[:, :] = (86, 78, 72)
    bh, bw = 16, 32
    for row in range(TEX // bh):
        off = 0 if row % 2 == 0 else bw // 2
        for col in range(-1, TEX // bw + 1):
            x0, y0 = col * bw + off + 2, row * bh + 2
            x1, y1 = x0 + bw - 4, y0 + bh - 4
            c = np.array([128, 64, 50]) + rng.integers(-16, 16, size=3)
            a[max(0, y0):min(TEX, y1), max(0, x0):min(TEX, x1)] = c
    a += rng.integers(-10, 10, size=(TEX, TEX, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def _tex_tech(rng):
    a = np.zeros((TEX, TEX, 3), dtype=np.int16)
    a[:, :] = (36, 42, 54)
    for i in range(0, TEX, 32):
        a[i:i + 2, :] = (58, 66, 82)
        a[:, i:i + 2] = (58, 66, 82)
    for cy in (12, 44):
        for cx in (12, 44):
            a[cy:cy + 8, cx:cx + 8] = (90, 190, 190)
            a[cy + 2:cy + 6, cx + 2:cx + 6] = (150, 235, 235)
    a += rng.integers(-6, 6, size=(TEX, TEX, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def _tex_slate(rng):
    a = np.zeros((TEX, TEX, 3), dtype=np.int16)
    a[:, :] = (72, 74, 86)
    for i in range(0, TEX, 8):
        a[:, i:i + 4] = (60, 62, 74)
    a += rng.integers(-12, 12, size=(TEX, TEX, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def make_wall_textures():
    """material id -> [side][shade] surfaces. side 1 = darker face."""
    rng = np.random.default_rng(7)
    arrays = [_tex_brick(rng), _tex_tech(rng), _tex_slate(rng)]
    shades = [1.0, 0.78, 0.58, 0.42, 0.30]
    out = []
    for arr in arrays:
        base = pygame.surfarray.make_surface(arr.transpose(1, 0, 2))
        sides = []
        for side_factor in (1.0, 0.82):
            levels = []
            for f in shades:
                s = base.copy()
                k = int(255 * f * side_factor)
                s.fill((k, k, k, 255), special_flags=pygame.BLEND_RGB_MULT)
                levels.append(s)
            sides.append(levels)
        out.append(sides)
    return out


def make_sprites():
    """Procedural billboard art: hovering drone + two pickups."""
    enemy = pygame.Surface((48, 64), pygame.SRCALPHA)
    pygame.draw.polygon(enemy, (32, 36, 46), [(11, 21), (2, 2), (19, 15)])
    pygame.draw.polygon(enemy, (32, 36, 46), [(37, 21), (46, 2), (29, 15)])
    pygame.draw.ellipse(enemy, (38, 42, 52), (6, 16, 36, 34))
    pygame.draw.ellipse(enemy, (62, 68, 82), (6, 16, 36, 34), 2)
    pygame.draw.circle(enemy, (232, 72, 52), (24, 32), 9)
    pygame.draw.circle(enemy, (255, 168, 110), (24, 32), 4)
    pygame.draw.ellipse(enemy, (30, 34, 44), (12, 47, 24, 12))
    pygame.draw.ellipse(enemy, (240, 96, 60), (15, 57, 18, 5))
    pygame.draw.ellipse(enemy, (255, 140, 90), (18, 58, 12, 3))

    enemy_hurt = enemy.copy()
    enemy_hurt.fill((130, 130, 130, 255), special_flags=pygame.BLEND_RGB_ADD)

    ammo = pygame.Surface((24, 24), pygame.SRCALPHA)
    pygame.draw.rect(ammo, (120, 104, 80), (2, 6, 20, 16))
    pygame.draw.rect(ammo, (52, 46, 40), (2, 6, 20, 16), 2)
    pygame.draw.rect(ammo, (232, 168, 70), (2, 6, 20, 5))
    pygame.draw.rect(ammo, (255, 214, 130), (6, 13, 4, 5))
    pygame.draw.rect(ammo, (255, 214, 130), (13, 13, 4, 5))

    health = pygame.Surface((24, 24), pygame.SRCALPHA)
    pygame.draw.rect(health, (40, 52, 56), (2, 5, 20, 17))
    pygame.draw.rect(health, (40, 52, 56), (2, 5, 20, 17), 2)
    pygame.draw.rect(health, (120, 220, 190), (10, 8, 5, 12))
    pygame.draw.rect(health, (120, 220, 190), (7, 11, 12, 5))

    return enemy, enemy_hurt, ammo, health


SHADES = [1.0, 0.78, 0.58, 0.42, 0.30]


def shaded(img, shade):
    s = img.copy()
    k = int(255 * SHADES[shade])
    s.fill((k, k, k, 255), special_flags=pygame.BLEND_RGB_MULT)
    return s

# ---- audio
def _tone(freq0, freq1, dur, kind="square", vol=0.30, noise=0.0):
    n = max(2, int(SR * dur))
    t = np.arange(n) / SR
    f = freq0 * (freq1 / freq0) ** (t / dur) if freq1 > 0 else np.full(n, freq0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    if kind == "square":
        w = np.sign(np.sin(phase))
    elif kind == "saw":
        w = 2.0 * ((phase / (2 * np.pi)) % 1.0) - 1.0
    else:
        w = np.sin(phase)
    if noise > 0:
        rng = np.random.default_rng(3)
        w = (1 - noise) * w + noise * rng.standard_normal(n)
    atk = np.minimum(1.0, np.arange(n) / (0.003 * SR))
    env = atk * np.exp(-3.2 * t / dur)
    data = np.clip(w * env * vol * 32767, -32767, 32767).astype(np.int16)
    return np.repeat(data[:, None], 2, axis=1)


class Audio:
    def __init__(self):
        self.ok, self.snd = False, {}
        try:
            self.snd = {
                "shoot":  pygame.sndarray.make_sound(_tone(420, 90, 0.16, "square", 0.32, 0.35)),
                "hit":    pygame.sndarray.make_sound(_tone(1100, 900, 0.06, "square", 0.22)),
                "kill":   pygame.sndarray.make_sound(_tone(320, 55, 0.38, "saw", 0.30)),
                "hurt":   pygame.sndarray.make_sound(_tone(150, 70, 0.30, "square", 0.30)),
                "pickup": pygame.sndarray.make_sound(_tone(660, 1320, 0.16, "triangle", 0.28)),
                "wave":   pygame.sndarray.make_sound(_tone(330, 660, 0.50, "triangle", 0.26)),
                "click":  pygame.sndarray.make_sound(_tone(180, 120, 0.05, "square", 0.18)),
            }
            self.ok = True
        except Exception:   # nosec B110 - audio is optional, game runs without it
            pass

    def play(self, name, vol=1.0):
        if self.ok:
            s = self.snd.get(name)
            if s:
                s.set_volume(vol)
                s.play()


# ---- spatial index
class SegmentGrid:
    """Uniform grid over the wall segments (the main engine optimisation).

    Collision, line-of-sight and spawn placement ask for the walls near a
    point or box about twenty times per frame.  The old near_box scanned
    every segment per call, which is what made dense maps crawl; this bins
    each segment into the grid cells its bbox touches, so a query reads a
    handful of cells instead.  A segment whose bbox would span more than
    GRID_MAX_CELLS cells goes on a short always-check list instead (the
    auto bounding wall is one), so the grid can never miss a wall.

    Query results are a conservative superset of the exact answer; callers
    keep their own exact tests, so behaviour is unchanged - just faster.
    """

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.big = np.empty(0, dtype=np.int64)   # oversized: always checked
        self.buckets = []
        self.empty = len(x0) == 0
        self.nx = self.ny = 1
        self.cell = 1.0
        self.gx0 = self.gy0 = 0.0
        if self.empty:
            return
        self.gx0, self.gy0 = float(x0.min()), float(y0.min())
        gx1, gy1 = float(x1.max()), float(y1.max())
        span = max(gx1 - self.gx0, gy1 - self.gy0, 1e-9)
        self.cell = span / GRID_DIV
        self.nx = max(1, int(math.ceil((gx1 - self.gx0) / self.cell)) + 1)
        self.ny = max(1, int(math.ceil((gy1 - self.gy0) / self.cell)) + 1)
        self.buckets = [[] for _ in range(self.nx * self.ny)]
        big = []
        for i in range(len(x0)):
            ix0, ix1 = self._ix(x0[i]), self._ix(x1[i])
            iy0, iy1 = self._iy(y0[i]), self._iy(y1[i])
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > GRID_MAX_CELLS:
                big.append(i)                  # one huge ring: always checked
                continue
            for iy in range(iy0, iy1 + 1):
                base = iy * self.nx
                for ix in range(ix0, ix1 + 1):
                    self.buckets[base + ix].append(i)
        self.big = np.array(big, dtype=np.int64)

    def _ix(self, x):
        """Column of x, clamped into the grid (a query box may hang off it)."""
        return min(self.nx - 1, max(0, int((x - self.gx0) / self.cell)))

    def _iy(self, y):
        """Row of y, clamped into the grid."""
        return min(self.ny - 1, max(0, int((y - self.gy0) / self.cell)))

    def near_box(self, minx, miny, maxx, maxy):
        """Indices of segments whose bbox overlaps the query box."""
        if self.empty:
            return np.empty(0, dtype=np.int64)
        cand = []
        for iy in range(self._iy(miny), self._iy(maxy) + 1):
            base = iy * self.nx
            for ix in range(self._ix(minx), self._ix(maxx) + 1):
                cand.extend(self.buckets[base + ix])
        if len(self.big):
            cand.extend(self.big.tolist())
        if not cand:
            return np.empty(0, dtype=np.int64)
        idx = np.unique(np.asarray(cand, dtype=np.int64))
        keep = ((self.x1[idx] >= minx) & (self.x0[idx] <= maxx) &
                (self.y1[idx] >= miny) & (self.y0[idx] <= maxy))
        return idx[keep]


# ---- raycaster
class Raycaster:
    def __init__(self, segments):
        seg = np.asarray(segments, dtype=np.float64).reshape(-1, 5)  # ax ay bx by tex
        self.ax, self.ay = seg[:, 0], seg[:, 1]
        self.sx, self.sy = seg[:, 2] - self.ax, seg[:, 3] - self.ay
        self.tex = seg[:, 4].astype(np.int64)
        self.side = np.where(np.abs(self.sx) > np.abs(self.sy), 0, 1)
        self.n = len(seg)
        self.x0 = np.minimum(self.ax, self.ax + self.sx)  # per-segment bbox,
        self.x1 = np.maximum(self.ax, self.ax + self.sx)  # for local queries
        self.y0 = np.minimum(self.ay, self.ay + self.sy)
        self.y1 = np.maximum(self.ay, self.ay + self.sy)
        self.grid = SegmentGrid(self.x0, self.y0, self.x1, self.y1)
        self.camx = 2.0 * np.arange(RES_W) / RES_W - 1.0
        self.k = math.tan(FOV / 2)
        self.floor = self._gradient((30, 26, 24), (120, 104, 88))
        self.ceil = self._gradient((60, 68, 88), (24, 26, 34))

    @staticmethod
    def _gradient(row0, rown):
        t = np.linspace(0.0, 1.0, RES_H)[:, None]
        arr = (np.array(row0)[None, :] * (1 - t) + np.array(rown)[None, :] * t).astype(np.uint8)
        arr = np.repeat(arr[:, None, :], RES_W, axis=1)          # (H, W, 3)
        return pygame.surfarray.make_surface(arr.transpose(1, 0, 2))

    def near_box(self, minx, miny, maxx, maxy):
        """Indices of segments whose bbox overlaps the query box.

        Conservative: any wall that could touch the box is included. Used
        by collision, line-of-sight and spawn placement so they never scan
        the whole map per call.  The SegmentGrid answers from a handful of
        cells and the exact bbox test keeps this contract unchanged.
        """
        return self.grid.near_box(minx, miny, maxx, maxy)

    def _visible(self, px, py, dirx, diry):
        """Indices of segments the FOV cone can reach (conservative test).

        A segment is dropped only when both endpoints lie beyond the same
        frustum boundary (behind the camera, or outside one edge line), in
        which case no ray can possibly hit it.
        """
        d0x, d0y = self.ax - px, self.ay - py
        d1x, d1y = d0x + self.sx, d0y + self.sy
        perpx, perpy = -diry, dirx
        dep0 = d0x * dirx + d0y * diry
        dep1 = d1x * dirx + d1y * diry
        sid0 = d0x * perpx + d0y * perpy
        sid1 = d1x * perpx + d1y * perpy
        k = self.k
        behind = (dep0 < -CULL_MARGIN) & (dep1 < -CULL_MARGIN)
        right = ((sid0 - dep0 * k) > CULL_MARGIN) & ((sid1 - dep1 * k) > CULL_MARGIN)
        left = ((-sid0 - dep0 * k) > CULL_MARGIN) & ((-sid1 - dep1 * k) > CULL_MARGIN)
        return np.nonzero(~(behind | right | left))[0]

    def render(self, surf, px, py, angle, horizon):
        dirx, diry = math.cos(angle), math.sin(angle)
        planex, planey = -diry * self.k, dirx * self.k
        rdx = dirx + planex * self.camx
        rdy = diry + planey * self.camx
        zbuf = np.full(RES_W, Z_FAR)
        ubuf = np.zeros(RES_W)
        tbuf = np.zeros(RES_W, dtype=np.int64)
        sbuf = np.zeros(RES_W, dtype=np.int64)
        vis = self._visible(px, py, dirx, diry)
        for start in range(0, len(vis), CHUNK):
            idx = vis[start:start + CHUNK]
            ax = self.ax[idx][:, None]
            ay = self.ay[idx][:, None]
            sx = self.sx[idx][:, None]
            sy = self.sy[idx][:, None]
            d0x, d0y = ax - px, ay - py
            denom = rdx[None, :] * sy - rdy[None, :] * sx
            good = np.abs(denom) > 1e-9
            safe = np.where(good, denom, 1.0)
            t = (d0x * sy - d0y * sx) / safe
            u = (d0x * rdy[None, :] - d0y * rdx[None, :]) / safe
            hit = good & (t > 0.02) & (u >= 0.0) & (u <= 1.0) & (t < zbuf[None, :])
            if hit.any():
                tt = np.where(hit, t, np.inf)
                rows = tt.argmin(axis=0)               # nearest hit per column
                cols = np.nonzero(hit.any(axis=0))[0]
                rws = rows[cols]
                zbuf[cols] = t[rws, cols]
                ubuf[cols] = u[rws, cols]
                tbuf[cols] = self.tex[idx[rws]]
                sbuf[cols] = self.side[idx[rws]]
        self._draw(surf, zbuf, ubuf, tbuf, sbuf, horizon)
        return zbuf

    def _draw(self, surf, zbuf, ubuf, tbuf, sbuf, horizon):
        h = int(horizon)
        surf.blit(self.ceil, (0, h - RES_H))
        surf.blit(self.floor, (0, h))
        tex_ids, sides, us, zs = tbuf.tolist(), sbuf.tolist(), ubuf.tolist(), zbuf.tolist()
        for x in range(RES_W):
            d = zs[x]
            if d >= Z_FAR:
                continue
            h_px = FOCAL * WALL_H / d
            y_bot = horizon + FOCAL * EYE_Z / d
            y_top = y_bot - h_px
            y0 = max(0, int(math.floor(y_top)))
            y1 = min(RES_H, int(math.ceil(y_bot)))
            if y1 <= y0:
                continue
            # only the visible texture rows are scaled: never build a
            # 30000-pixel strip for a wall the player is standing against
            ty0 = max(0, min(TEX - 1, int((y0 - y_top) / h_px * TEX)))
            ty1 = max(ty0 + 1, min(TEX, int(math.ceil((y1 - y_top) / h_px * TEX))))
            shade = min(4, int(d * 0.45))
            tex = WALL_TEX[tex_ids[x]][sides[x]][shade]
            tx = int(us[x] * TEX) % TEX
            strip = tex.subsurface(tx, ty0, 1, ty1 - ty0)
            surf.blit(pygame.transform.scale(strip, (1, y1 - y0)), (x, y0))

# ---- entities

class Player:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.angle = 0.0
        self.hp, self.ammo = 100, 60
        self.fire_cd = self.recoil = self.flash = 0.0
        self.hurt = self.shake = self.walk = 0.0
        self.moving = False


class Enemy:
    def __init__(self, x, y, hp=100, speed=1.45):
        self.x, self.y = x, y
        self.hp, self.speed = hp, speed
        self.dead, self.dead_t = False, 0.0
        self.hurt_t = self.atk_cd = 0.0
        self.phase = random.uniform(0, 6.28)   # nosec B311 - gameplay randomness
        self._cache = {}

    def image(self, shade):
        key = ("hurt" if self.hurt_t > 0 else "norm", shade)
        if key not in self._cache:
            base = (SPRITE_ENEMY_HURT if key[0] == "hurt" else SPRITE_ENEMY)
            self._cache[key] = shaded(base, shade)
        return self._cache[key]

    def sprite(self, t, shade):
        h, z0 = 0.85, 0.05 + 0.04 * math.sin(t * 2.1 + self.phase)
        if self.dead:
            f = min(1.0, self.dead_t / 0.85)
            h, z0 = 0.85 * (1.0 - 0.75 * f), -0.35 * f
        return self.image(shade), h, z0


class Pickup:
    def __init__(self, x, y, kind):
        self.x, self.y, self.kind = x, y, kind
        self.taken = False
        self.phase = random.uniform(0, 6.28)   # nosec B311 - gameplay randomness
        self._cache = {}

    def image(self, shade):
        if shade not in self._cache:
            base = SPRITE_AMMO if self.kind == "ammo" else SPRITE_HEALTH
            self._cache[shade] = shaded(base, shade)
        return self._cache[shade]

    def sprite(self, t, shade):
        return self.image(shade), 0.38, 0.12 + 0.05 * math.sin(t * 2.4 + self.phase)


# ---- game
class Game:
    def __init__(self, map_path=None, cell=1.0):
        self.map_path, self.cell = map_path, cell
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("GeoDoom - 2.5D raycast FPS")
        self.font = pygame.font.Font(None, 26)
        self.font_big = pygame.font.Font(None, 72)
        self._loading("preparing renderer...")
        self.internal = pygame.Surface((RES_W, RES_H))
        self._big = pygame.Surface((WIN_W + 32, WIN_H + 32))
        self.clock = pygame.time.Clock()
        self.audio = Audio()
        self._vignette = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        self._vignette.fill((200, 24, 20, 255))
        if map_path and str(map_path).lower().endswith((".geojson", ".json")):
            self._load_geojson(map_path, cell)
        else:
            self._load_map()
        self.reset()

    def _loading(self, text):
        """Show a live loading screen; mirror the stage to stdout and log."""
        line = "[load] " + text
        print(line, flush=True)
        log(line)
        try:
            self.screen.fill((18, 20, 26))
            t = self.font_big.render("GEODOOM", True, (235, 238, 245))
            self.screen.blit(t, (WIN_W // 2 - t.get_width() // 2, WIN_H // 2 - 90))
            s = self.font.render(text, True, (120, 210, 210))
            self.screen.blit(s, (WIN_W // 2 - s.get_width() // 2, WIN_H // 2 + 10))
            s2 = self.font.render("map loading - please wait", True, (140, 148, 160))
            self.screen.blit(s2, (WIN_W // 2 - s2.get_width() // 2, WIN_H // 2 + 52))
            pygame.display.flip()
            pygame.event.pump()                 # keep the window responsive
        except Exception:   # nosec B110 - loading screen is best effort
            pass

    # ---- world ----
    def _load_map(self):
        self._loading("building built-in arena...")
        rows = MAP
        w, h = len(rows[0]), len(rows)
        if not all(len(r) == w for r in rows):
            raise ValueError("MAP rows must all be the same length")

        def solid(cx, cy):
            if cx < 0 or cy < 0 or cx >= w or cy >= h:
                return True
            return rows[cy][cx] in MAT

        segs, pickups = [], []
        self.spawn_points = []
        px = py = None
        for cy in range(h):
            for cx in range(w):
                ch = rows[cy][cx]
                if ch in MAT:
                    x, y, m = float(cx), float(cy), MAT[ch]
                    if not solid(cx, cy - 1):
                        segs.append((x, y, x + 1, y, m))
                    if not solid(cx, cy + 1):
                        segs.append((x + 1, y + 1, x, y + 1, m))
                    if not solid(cx - 1, cy):
                        segs.append((x, y + 1, x, y, m))
                    if not solid(cx + 1, cy):
                        segs.append((x + 1, y, x + 1, y + 1, m))
                elif ch == "P":
                    px, py = cx + 0.5, cy + 0.5
                elif ch == "S":
                    self.spawn_points.append((cx + 0.5, cy + 0.5))
                elif ch == "A":
                    pickups.append(Pickup(cx + 0.5, cy + 0.5, "ammo"))
                elif ch == "H":
                    pickups.append(Pickup(cx + 0.5, cy + 0.5, "health"))
        self.spawn_points += [(1.5, 1.5), (w - 1.5, 1.5), (1.5, h - 1.5), (w - 1.5, h - 1.5)]
        self.player_start = (px, py)
        self.start_pickups = pickups
        self.segs_py = segs
        self.ray = Raycaster(segs)
        self.minimap = self._build_minimap(rows, w, h)
        self.mm_scale = float(CELL)
        self.map_name = "built-in arena"
        log("built-in arena: %d wall segments" % len(segs))
        print("built-in arena: %d wall segments" % len(segs), flush=True)

    @staticmethod
    def _build_minimap(rows, w, h):
        m = pygame.Surface((w * CELL, h * CELL), pygame.SRCALPHA)
        m.fill((10, 12, 16, 205))
        colors = [(96, 62, 52), (60, 74, 96), (88, 92, 110)]
        for cy in range(h):
            for cx in range(w):
                ch = rows[cy][cx]
                if ch in MAT:
                    pygame.draw.rect(m, colors[MAT[ch]], (cx * CELL, cy * CELL, CELL, CELL))
        return m

    def _load_geojson(self, path, cell=1.0):
        t0 = time.time()
        self._loading("reading map: %s" % os.path.basename(str(path)))
        data = load_geojson_map(path, cell=cell)
        self.map_name = data["name"]
        self._loading("building wall list (%d segments)..." % len(data["segments"]))
        self.segs_py = data["segments"]
        self.ray = Raycaster(self.segs_py)
        self._loading("building minimap...")
        w, h = data["size"]
        self.minimap, self.mm_scale = self._build_minimap_segs(w, h)
        self._loading("placing player and spawns...")
        sx, sy = data["player_start"] or self._open_point(w, h)
        self.player_start = self.collide(sx, sy, PLAYER_R)
        spawns = data["spawns"] or self._default_spawns(w, h)
        if len(spawns) > MAX_SPAWNS:
            stride = int(math.ceil(len(spawns) / float(MAX_SPAWNS)))
            spawns = spawns[::stride][:MAX_SPAWNS]
        self.spawn_points = [self.collide(x, y, 0.35) for x, y in spawns]
        pickups = data["pickups"]
        if len(pickups) > MAX_PICKUPS:
            pickups = sorted(pickups, key=lambda pk:
                    (pk[0] - sx) ** 2 + (pk[1] - sy) ** 2)[:MAX_PICKUPS]
        self.start_pickups = [Pickup(x, y, kind) for x, y, kind in pickups]
        msg = ("loaded %s: %d wall segments, %d spawn points, %d pickups, "
               "world %.1f x %.1f units at cell %.6g ground units per world unit "
               "(%d vertices in, decimation %.3f, %d zero-length and "
               "%d sub-scale rings dropped)")
        msg %= (self.map_name, len(self.segs_py), len(self.spawn_points),
                len(self.start_pickups), w, h, data["cell"], data["vertices"],
                data["simplify"], data["dropped"], data["rings_dropped"])
        print(msg, flush=True)
        log(msg + "  [load %.2fs]" % (time.time() - t0))
        if data.get("malformed"):
            log("%d feature(s) had unreadable geometry and were skipped"
                % data["malformed"])
        if len(spawns) < len(data["spawns"]) or len(pickups) < len(data["pickups"]):
            log("point features capped for playability: %d/%d spawns, %d/%d pickups kept"
                % (len(spawns), len(data["spawns"]),
                   len(pickups), len(data["pickups"])))
        if len(self.segs_py) > 5000:
            log("dense map: raise --cell or export fewer wall features if frames are slow")

    def _build_minimap_segs(self, w, h):
        """Minimap for arbitrary geometry: every wall segment drawn as a line.

        The scale shrinks with map size so the surface never exceeds
        ~420 px per side (a big map must not request a gigabyte surface).
        """
        c = min(float(CELL), 420.0 / max(w, h, 1e-6))
        m = pygame.Surface((int(w * c) + 2, int(h * c) + 2), pygame.SRCALPHA)
        m.fill((10, 12, 16, 205))
        colors = [(150, 96, 80), (92, 118, 150), (132, 138, 164)]
        lw = max(1, int(c * 0.5))
        for (ax, ay, bx, by, mat) in self.segs_py:
            pygame.draw.line(m, colors[int(mat) % 3],
                    (ax * c + 1, ay * c + 1), (bx * c + 1, by * c + 1), lw)
        return m, c

    def _clearance(self, x, y, reach=3.0):
        """Distance from (x, y) to the nearest wall, capped at `reach`."""
        r = self.ray
        idx = r.near_box(x - reach, y - reach, x + reach, y + reach)
        if len(idx) == 0:
            return reach
        ax, ay, sx, sy = r.ax[idx], r.ay[idx], r.sx[idx], r.sy[idx]
        t = np.clip(((x - ax) * sx + (y - ay) * sy) /
                    (sx * sx + sy * sy), 0.0, 1.0)
        dx = x - (ax + t * sx)
        dy = y - (ay + t * sy)
        return min(reach, float(np.min(np.sqrt(dx * dx + dy * dy))))

    def _open_point(self, w, h):
        """Most open spot in the bounds: grid-sample the max wall clearance.

        The grid coarsens on dense maps so this can never stall the load.
        """
        g = 24 if self.ray.n < 40000 else 10
        best, best_d = (w * 0.5, h * 0.5), -1.0
        for gy in range(g):
            for gx in range(g):
                x, y = w * (gx + 0.5) / g, h * (gy + 0.5) / g
                d = self._clearance(x, y)
                if d > best_d:
                    best, best_d = (x, y), d
        return best

    def _default_spawns(self, w, h):
        pts = [(1.3, 1.3), (w - 1.3, 1.3), (1.3, h - 1.3), (w - 1.3, h - 1.3)]
        pts.append(self._open_point(w, h))
        return pts

    def reset(self):

        px, py = self.player_start
        self.player = Player(px, py)
        self.enemies = []
        self.pickups = [Pickup(p.x, p.y, p.kind) for p in self.start_pickups]
        self.wave = 0
        self.wave_active = False
        self.break_timer = 1.2
        self.kills = self.shots = self.hits = 0
        self.banner, self.banner_t = "", 0.0
        self.hitmark = 0.0
        self.time = 0.0
        self.state = "title"

    def begin(self):
        self.state = "playing"
        pygame.event.set_grab(True)
        pygame.mouse.set_visible(False)

    def start_wave(self):
        self.wave += 1
        n = min(2 + self.wave, 9)
        pts = [p for p in self.spawn_points
               if math.hypot(p[0] - self.player.x, p[1] - self.player.y) > 6.0]
        if not pts:
            pts = list(self.spawn_points)
        random.shuffle(pts)                    # nosec B311 - gameplay randomness
        for i in range(n):
            x, y = pts[i % len(pts)]
            self.enemies.append(Enemy(x + random.uniform(-0.2, 0.2),  # nosec B311
                    y + random.uniform(-0.2, 0.2),                   # nosec B311
                    hp=80 + self.wave * 8,
                    speed=min(2.1, 1.35 + 0.07 * self.wave)))
        self.wave_active = True
        self.banner = "WAVE %d  //  %d HOSTILES" % (self.wave, n)
        self.banner_t = 3.0
        self.audio.play("wave")

    # ---- helpers ----
    def collide(self, x, y, radius):
        """Push (x, y) out of any wall it overlaps (vectorised, deepest first)."""
        r = self.ray
        idx = r.near_box(x - radius, y - radius, x + radius, y + radius)
        if len(idx) == 0:
            return x, y
        ax, ay, sx, sy = r.ax[idx], r.ay[idx], r.sx[idx], r.sy[idx]
        L2 = np.maximum(sx * sx + sy * sy, 1e-12)
        for _ in range(4):
            t = np.clip(((x - ax) * sx + (y - ay) * sy) / L2, 0.0, 1.0)
            cx, cy = ax + t * sx, ay + t * sy
            dx, dy = x - cx, y - cy
            d2 = dx * dx + dy * dy
            pen = (radius * radius) - d2
            i = int(np.argmax(pen))
            if pen[i] <= 0.0:
                break
            d = math.sqrt(d2[i])
            if d > 1e-6:
                x += dx[i] / d * (radius - d)
                y += dy[i] / d * (radius - d)
            else:                    # degenerate: push sideways
                L = math.sqrt(L2[i])
                x += -sy[i] / L * radius
                y += sx[i] / L * radius
        return x, y

    def los_clear(self, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return True
        rdx, rdy = dx / d, dy / d
        r = self.ray
        idx = r.near_box(min(x1, x2) - 0.1, min(y1, y2) - 0.1,
                    max(x1, x2) + 0.1, max(y1, y2) + 0.1)
        if len(idx) == 0:
            return True
        sy, sx = r.sy[idx], r.sx[idx]
        denom = rdx * sy - rdy * sx
        ok = np.abs(denom) > 1e-9
        safe = np.where(ok, denom, 1.0)
        d0x, d0y = r.ax[idx] - x1, r.ay[idx] - y1
        t = (d0x * sy - d0y * sx) / safe
        u = (d0x * rdy - d0y * rdx) / safe
        blocked = ok & (t > 0.03) & (t < d - 0.03) & (u >= 0.0) & (u <= 1.0)
        return not bool(blocked.any())

    def fire(self):
        p = self.player
        if p.fire_cd > 0:
            return
        if p.ammo <= 0:
            p.fire_cd = 0.25
            self.audio.play("click")
            return
        p.fire_cd, p.ammo = 0.26, p.ammo - 1
        p.recoil, p.flash = 1.0, 1.0
        self.shots += 1
        self.audio.play("shoot")
        ca, sa = math.cos(p.angle), math.sin(p.angle)
        best, best_d = None, 1e9
        for e in self.enemies:
            if e.dead:
                continue
            ax, ay = e.x - p.x, e.y - p.y
            along = ax * ca + ay * sa
            side = -ax * sa + ay * ca
            if along <= 0.1 or abs(side) > 0.42 or along >= best_d:
                continue
            if not self.los_clear(p.x, p.y, e.x, e.y):
                continue
            best, best_d = e, along
        if best:
            best.hp -= 34
            best.hurt_t = 0.14
            self.hitmark, self.hits = 0.18, self.hits + 1
            self.audio.play("hit")
            if best.hp <= 0:
                best.dead = True
                best.dead_t = 0.0
                self.kills += 1
                self.audio.play("kill")
                if random.random() < 0.45:     # nosec B311 - gameplay randomness
                    self.pickups.append(Pickup(best.x, best.y, "ammo"))
                elif random.random() < 0.5:    # nosec B311 - gameplay randomness
                    self.pickups.append(Pickup(best.x, best.y, "health"))

    # ---- update ----
    def update(self, dt):
        self.time += dt
        p = self.player
        p.fire_cd = max(0.0, p.fire_cd - dt)
        p.recoil = max(0.0, p.recoil - dt * 5.5)
        p.flash = max(0.0, p.flash - dt * 9.0)
        p.hurt = max(0.0, p.hurt - dt * 1.6)
        p.shake = max(0.0, p.shake - dt * 14.0)
        self.hitmark = max(0.0, self.hitmark - dt * 3.5)
        self.banner_t = max(0.0, self.banner_t - dt)

        keys = pygame.key.get_pressed()
        p.angle += ((keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * 2.4) * dt
        speed = 4.4 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 2.9
        mf = (keys[pygame.K_w] or keys[pygame.K_UP]) - (keys[pygame.K_s] or keys[pygame.K_DOWN])
        ms = keys[pygame.K_d] - keys[pygame.K_a]
        dx = math.cos(p.angle) * mf + math.cos(p.angle + math.pi / 2) * ms
        dy = math.sin(p.angle) * mf + math.sin(p.angle + math.pi / 2) * ms
        norm = math.hypot(dx, dy)
        p.moving = norm > 0.01
        if p.moving:
            step = speed * dt / norm
            p.x, p.y = self.collide(p.x + dx * step, p.y + dy * step, PLAYER_R)
            p.walk += dt * speed * 2.2

        if pygame.mouse.get_pressed()[0]:
            self.fire()

        for e in self.enemies:
            if e.dead:
                e.dead_t += dt
                continue
            e.hurt_t = max(0.0, e.hurt_t - dt)
            e.atk_cd = max(0.0, e.atk_cd - dt)
            dx, dy = p.x - e.x, p.y - e.y
            dist = math.hypot(dx, dy)
            if dist < 14 and self.los_clear(e.x, e.y, p.x, p.y) and dist > 1.05:
                step = e.speed * dt / dist
                e.x, e.y = self.collide(e.x + dx * step, e.y + dy * step, 0.30)
            if dist < 1.25 and e.atk_cd <= 0:
                e.atk_cd = 1.0
                dmg = 9 + random.randint(0, 4)  # nosec B311 - gameplay randomness
                p.hp = max(0, p.hp - dmg)
                p.hurt = 1.0
                p.shake = min(9.0, p.shake + dmg * 0.5)
                self.audio.play("hurt")
                if p.hp <= 0:
                    self.state = "gameover"
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)

        for i in range(len(self.enemies)):
            a = self.enemies[i]
            if a.dead:
                continue
            for j in range(i + 1, len(self.enemies)):
                b = self.enemies[j]
                if b.dead:
                    continue
                dx, dy = b.x - a.x, b.y - a.y
                d2 = dx * dx + dy * dy
                if 1e-9 < d2 < 0.42 * 0.42:
                    d = math.sqrt(d2)
                    push = (0.42 - d) * 0.5
                    a.x -= dx / d * push
                    a.y -= dy / d * push
                    b.x += dx / d * push
                    b.y += dy / d * push

        self.enemies = [e for e in self.enemies if not (e.dead and e.dead_t > 0.9)]

        for pk in self.pickups:
            if pk.taken:
                continue
            if math.hypot(pk.x - p.x, pk.y - p.y) < 0.55:
                if pk.kind == "ammo":
                    p.ammo += 30
                    self.banner = "+30 AMMO"
                else:
                    p.hp = min(100, p.hp + 25)
                    self.banner = "+25 HP"
                pk.taken = True
                self.banner_t = 1.6
                self.audio.play("pickup")

        if self.wave_active:
            if not any(not e.dead for e in self.enemies):
                self.wave_active = False
                self.break_timer = 3.5
                p.hp = min(100, p.hp + 10)
                self.banner = "WAVE %d CLEARED   //   +10 HP" % self.wave
                self.banner_t = 3.0
                self.audio.play("wave")
        else:
            self.break_timer -= dt
            if self.break_timer <= 0:
                self.start_wave()

# ---- rendering ----
    def horizon(self):
        p = self.player
        bob = math.sin(p.walk) * 2.2 if p.moving else 0.0
        return RES_H / 2 + bob + p.recoil * 6.0

    def render(self):
        self._horizon = self.horizon()
        self.zbuf = self.ray.render(self.internal, self.player.x, self.player.y,
                    self.player.angle, self._horizon)
        self._draw_sprites()
        if self.player.shake > 0.3:
            pygame.transform.scale(self.internal, (WIN_W + 32, WIN_H + 32), self._big)
            ox = int(random.uniform(-1, 1) * self.player.shake * 1.4) - 16  # nosec B311
            oy = int(random.uniform(-1, 1) * self.player.shake * 1.4) - 16  # nosec B311
            self.screen.blit(self._big, (ox, oy))
        else:
            pygame.transform.scale(self.internal, (WIN_W, WIN_H), self.screen)
        self._draw_weapon()
        self._draw_hud()
        self._draw_minimap()

    def _draw_sprites(self):
        p = self.player
        dirx, diry = math.cos(p.angle), math.sin(p.angle)
        k = math.tan(FOV / 2)
        planex, planey = -diry * k, dirx * k
        inv = 1.0 / (planex * diry - dirx * planey)
        horizon = self._horizon
        items = [e for e in self.enemies] + [q for q in self.pickups if not q.taken]
        items.sort(key=lambda s: -((s.x - p.x) ** 2 + (s.y - p.y) ** 2))
        zl = self.zbuf.tolist()          # one copy for every sprite
        for sp in items:
            sx, sy = sp.x - p.x, sp.y - p.y
            tx = inv * (diry * sx - dirx * sy)
            ty = inv * (-planey * sx + planex * sy)
            if ty < 0.22:
                continue
            shade = min(4, int(ty * 0.45) + (3 if getattr(sp, "dead", False) else 0))
            img, world_h, z0 = sp.sprite(self.time, shade)
            h_px = FOCAL * world_h / ty
            w_px = h_px * img.get_width() / img.get_height()
            y_bot = horizon + FOCAL * (EYE_Z - z0) / ty
            x_left = (RES_W / 2) * (1.0 + tx / ty) - w_px / 2
            sw, sh = max(1, int(w_px)), max(1, int(h_px))
            scaled = pygame.transform.scale(img, (sw, sh))
            top = int(y_bot - h_px)
            x0, x1 = max(0, int(x_left)), min(RES_W, int(x_left + w_px) + 1)
            for x in range(x0, x1):
                if zl[x] <= ty:
                    continue
                src_x = int((x - x_left) / w_px * sw)
                if 0 <= src_x < sw:
                    self.internal.blit(scaled.subsurface(src_x, 0, 1, sh), (x, top))

    def _draw_weapon(self):
        p = self.player
        cx = WIN_W // 2 + int(math.sin(p.walk * 0.5) * (14 if p.moving else 0))
        cy = WIN_H + 10 + int(p.recoil * 46)
        gun = [(cx - 120, cy), (cx + 120, cy), (cx + 92, cy - 150),
               (cx + 34, cy - 205), (cx - 34, cy - 205), (cx - 92, cy - 150)]
        pygame.draw.polygon(self.screen, (44, 47, 56), gun)
        pygame.draw.polygon(self.screen, (78, 84, 98), gun, 3)
        pygame.draw.rect(self.screen, (30, 32, 38), (cx - 26, cy - 262, 52, 72))
        pygame.draw.rect(self.screen, (86, 92, 106), (cx - 26, cy - 262, 52, 72), 3)
        pygame.draw.rect(self.screen, (94, 205, 205), (cx - 58, cy - 150, 116, 12))
        if p.flash > 0.02:
            r = 40 + 90 * p.flash
            pts = []
            for i in range(12):
                ang = i * math.pi / 6
                rr = r if i % 2 == 0 else r * 0.42
                pts.append((cx + math.cos(ang) * rr, cy - 272 + math.sin(ang) * rr * 1.15))
            pygame.draw.polygon(self.screen, (255, 220, 120), pts)
            pygame.draw.circle(self.screen, (255, 250, 210), (cx, cy - 272), int(26 * p.flash) + 8)

    def _draw_hud(self):
        p = self.player
        pygame.draw.rect(self.screen, (18, 20, 26), (28, WIN_H - 78, 264, 38))
        col = (94, 205, 205) if p.hp > 35 else (226, 86, 70)
        pygame.draw.rect(self.screen, col, (32, WIN_H - 74, int(252 * p.hp / 100), 30))
        self.screen.blit(self.font.render("HP %d" % p.hp, True, (16, 18, 22)), (40, WIN_H - 68))
        self.screen.blit(self.font.render("AMMO %d" % p.ammo, True, (235, 238, 245)),
                    (WIN_W - 220, WIN_H - 68))
        self.screen.blit(self.font.render("WAVE %d     KILLS %d     //     %s"
                    % (self.wave, self.kills, self.map_name),
                    True, (200, 206, 216)), (30, 22))

        cx, cy = WIN_W // 2, WIN_H // 2
        c = (255, 90, 70) if self.hitmark > 0 else (245, 245, 250)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            pygame.draw.line(self.screen, c, (cx + dx * 9, cy + dy * 9),
                             (cx + dx * 19, cy + dy * 19), 3)
        pygame.draw.circle(self.screen, c, (cx, cy), 3)
        if self.hitmark > 0:
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                pygame.draw.line(self.screen, (255, 200, 80),
                    (cx + sx * 11, cy + sy * 11), (cx + sx * 28, cy + sy * 28), 4)

        if p.hurt > 0:
            self._vignette.set_alpha(int(80 * p.hurt))
            self.screen.blit(self._vignette, (0, 0))

        if self.banner_t > 0:
            t = self.font.render(self.banner, True, (235, 238, 245))
            t.set_alpha(int(255 * min(1.0, self.banner_t / 1.2)))
            self.screen.blit(t, (WIN_W // 2 - t.get_width() // 2, 56))

    def _draw_minimap(self):
        m = self.minimap
        s = self.mm_scale
        mw, mh = m.get_size()
        ox, oy = WIN_W - mw - 18, 18
        self.screen.blit(m, (ox, oy))
        p = self.player
        px, py = ox + p.x * s, oy + p.y * s
        pts = [(px + math.cos(p.angle + a) * 10, py + math.sin(p.angle + a) * 10)
               for a in (0, 2.5, -2.5)]
        pygame.draw.polygon(self.screen, (240, 240, 245), pts)
        for e in self.enemies:
            if not e.dead:
                pygame.draw.circle(self.screen, (230, 80, 64),
                    (int(ox + e.x * s), int(oy + e.y * s)), 4)
        for pk in self.pickups:
            if not pk.taken:
                pygame.draw.circle(self.screen, (110, 220, 160),
                    (int(ox + pk.x * s), int(oy + pk.y * s)), 3)

    def overlay(self, title, lines, foot):
        s = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        s.fill((8, 9, 12, 190))
        self.screen.blit(s, (0, 0))
        y = WIN_H // 2 - 110
        t = self.font_big.render(title, True, (235, 238, 245))
        self.screen.blit(t, (WIN_W // 2 - t.get_width() // 2, y))
        y += 90
        for line in lines:
            t = self.font.render(line, True, (176, 184, 198))
            self.screen.blit(t, (WIN_W // 2 - t.get_width() // 2, y))
            y += 34
        if foot:
            t = self.font.render(foot, True, (120, 210, 210))
            self.screen.blit(t, (WIN_W // 2 - t.get_width() // 2, y + 16))

    # ---- events / loop ----
    def events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if self.state == "playing":
                        self.state = "paused"
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                    elif self.state == "paused":
                        self.begin()
                elif ev.key == pygame.K_RETURN and self.state == "title":
                    self.begin()
                elif ev.key == pygame.K_r and self.state == "gameover":
                    self.reset()
                    self.begin()
                elif ev.key == pygame.K_q and self.state == "paused":
                    self.reset()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                if self.state == "title":
                    self.begin()
                elif self.state == "gameover":
                    self.reset()
                    self.begin()
                elif self.state == "playing":
                    self.fire()
            elif ev.type == pygame.MOUSEMOTION:
                if self.state == "playing" and pygame.event.get_grab():
                    self.player.angle += ev.rel[0] * 0.0032

    def run(self):
        frames, t_sum, first_logged = 0, 0.0, False
        while True:
            dt = min(0.05, self.clock.tick(FPS) / 1000.0)
            t0 = time.time()
            self.events()
            if self.state == "title":
                self.time += dt
                self.player.angle += dt * 0.18
            elif self.state == "playing":
                self.update(dt)
            self.render()
            if self.state == "title":
                self.overlay("GEODOOM",
                    ["WASD move   //   mouse or arrows turn   //   click fire",
                    "SHIFT run   //   ESC pause   //   survive the waves"],
                    "Click or press ENTER to deploy")
            elif self.state == "paused":
                self.overlay("PAUSED", ["WAVE %d   //   %d kills" % (self.wave, self.kills)],
                    "ESC resume   //   Q quit to title")
            elif self.state == "gameover":
                acc = (100 * self.hits // self.shots) if self.shots else 0
                self.overlay("YOU DIED",
                    ["Waves survived: %d" % max(0, self.wave - 1),
                    "Kills: %d        Accuracy: %d%%" % (self.kills, acc)],
                    "Press R to redeploy")
            pygame.display.flip()
            frame_ms = (time.time() - t0) * 1000.0
            frames += 1
            t_sum += frame_ms
            if not first_logged:
                first_logged = True
                log("first frame rendered in %.1f ms" % frame_ms)
                print("first frame rendered in %.1f ms" % frame_ms, flush=True)
            if frames % 120 == 0:
                log("avg frame %.1f ms over last 120 frames" % (t_sum / 120.0))
                print("avg frame %.1f ms over last 120 frames" % (t_sum / 120.0), flush=True)
                t_sum = 0.0


# ---- startup
def _show_fatal(text):
    """Best effort: show the traceback in a window when no console exists."""
    try:
        pygame.init()
        screen = pygame.display.set_mode((900, 560))
        pygame.display.set_caption("GeoDoom - fatal error")
        font = pygame.font.Font(None, 22)
        screen.fill((18, 20, 26))
        y = 16
        lines = ("doom_arena.py failed - full details in:", LOG_PATH, "") + tuple(text.splitlines())
        done = False
        for line in lines:
            for i in range(0, max(1, len(line)), 100):
                screen.blit(font.render(line[i:i + 100], True, (235, 120, 110)), (16, y))
                y += 24
                if y > 540:
                    done = True
                    break
            if done:
                break
        pygame.display.flip()
        while True:
            for ev in pygame.event.get():
                if ev.type in (pygame.QUIT, pygame.KEYDOWN):
                    return
            time.sleep(0.05)
    except Exception:   # nosec B110 - crash reporting must never crash
        pass


def main():
    global WALL_TEX, SPRITE_ENEMY, SPRITE_ENEMY_HURT, SPRITE_AMMO, SPRITE_HEALTH
    global LOG_PATH
    try:
        map_path, cell, log_path = parse_args(sys.argv[1:])
    except ValueError as exc:
        sys.stderr.write("doom_arena: %s\n" % exc)
        sys.stderr.write("usage: python doom_arena.py [map.geojson] "
                         "[--cell N|auto] [--log PATH]\n")
        sys.exit(2)
    if log_path:
        LOG_PATH = os.path.abspath(log_path)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:   # nosec B110 - stdio may not support reconfigure
        pass
    log("=" * 20 + " run start " + "=" * 20)
    log("argv=%s" % (sys.argv,))
    log("python=%s pygame=%s numpy=%s" % (sys.executable, pygame.version.ver, np.__version__))
    print("doom_arena starting", flush=True)
    print("  map: %s" % (map_path or "(built-in arena)"), flush=True)
    print("  cell: %s" % cell, flush=True)
    print("  log: %s" % LOG_PATH, flush=True)
    try:
        pygame.mixer.pre_init(SR, -16, 2)
        pygame.init()
        WALL_TEX = make_wall_textures()
        SPRITE_ENEMY, SPRITE_ENEMY_HURT, SPRITE_AMMO, SPRITE_HEALTH = make_sprites()
        log("window %dx%d, buffer %dx%d" % (WIN_W, WIN_H, RES_W, RES_H))
        Game(map_path, cell).run()
    except Exception:
        tb = traceback.format_exc()
        log("FATAL\n" + tb)
        try:
            sys.stderr.write(tb)
            sys.stderr.flush()
        except Exception:   # nosec B110 - stderr may be gone
            pass
        _show_fatal(tb)
        sys.exit(1)


if __name__ == "__main__":
    main()
