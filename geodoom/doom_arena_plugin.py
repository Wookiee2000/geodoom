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
doom_arena_plugin.py -- "GeoDoom" QGIS plugin
=============================================

Exports selected vector layers to one GeoJSON map and launches the
standalone 2.5D raycasting game (doom_arena.py) on it.

GeoDoom is an independent, unofficial project. It is not affiliated with
or endorsed by id Software or ZeniMax Media, and uses none of Doom's code,
art or data. "Doom" is a trademark of id Software LLC / ZeniMax Media.

GeoJSON contract (same seam as City_Maze_Doom):
    polygons / linestrings -> wall segments ("material": brick | tech | slate)
    points                 -> player start / enemy spawns / pickups
                              ("type": player | spawn | ammo | health)

UNITS -- read this before changing anything:
    The file keeps the PROJECT's real coordinates (lon/lat degrees for a
    geographic project, map units for a projected one). Nothing is
    rewritten except one case: a projected LOCAL GRID (every coordinate
    inside +/-180, +/-90) is shifted by +10000 so the engine cannot
    mistake it for lon/lat -- see _shift_geometry. The engine understands
    both flavours natively: it projects geographic coordinates to metres
    itself (kx = 111320*cos(mean lat), ky = 110574) and uses non-geographic
    coordinates as they are. So --cell is always passed in the units the
    engine will READ the file in -- ground metres for a geographic project
    (the engine's own "m/unit" in its log line), map units for a projected
    one -- measured with QGIS geodesy (QgsDistanceArea), never with a
    formula of this plugin's own.

    Both earlier versions of this seam broke the same way -- the plugin
    and the engine disagreed about what a unit was:
      * --cell computed in degrees while the engine expected metres ->
        world ~110,000x too big (empty plane)
      * coordinates rewritten into small game units (0..112, 0..79) while
        the engine reads ANY coordinate set inside +/-180, +/-90 as lon/lat
        -> the map was projected as if it spanned half of Africa (world
        9,664 km across -- the same empty plane)
    The invariant to preserve: FILE = real map coordinates as QGIS sees
    them, CELL = ground units per world unit, both in the same ground space.

Scale modes (they only choose the cell):
    fit typical building  median wall footprint -> 8 world units (default)
    fit map               the map spans ~40 world units
    manual                the cell box, per world unit

Also:
    * clip to the map canvas extent by default (zoom to the area to play in)
    * the size warning counts features INSIDE the clip extent
    * the clip rect is handed to QgsFeatureRequest.setFilterRect, so the
      provider's spatial index does the filtering instead of a full scan
    * features are read twice and streamed to disk (flat memory); Qt events
      are processed every 200 features so QGIS never freezes
    * the staging file is created per-user with tempfile.mkstemp (never a
      predictable shared name) and the finished export is parsed with
      json.load() before it replaces the map, so a corrupt export can
      never reach the game
    * one export at a time: the action buttons are disabled while it runs
    * game output lands in doom_arena_game.log BESIDE THIS FILE (trimmed
      to the last 64 KB whenever it passes 1 MB); the dialog shows the log
      tail after launch and stays open
"""

import json
import os
import random                                    # nosec B311
import shlex
import statistics
import subprocess                                # nosec B404
import sys
import tempfile
import time
import traceback

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QAction, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)
from qgis.core import (
    Qgis, QgsCoordinateTransform, QgsDistanceArea, QgsFeatureRequest,
    QgsGeometry, QgsPointXY, QgsProject, QgsRectangle, QgsVectorLayer,
    QgsWkbTypes,
)

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = os.path.join(PLUGIN_DIR, "doom_arena.py")
WALL_MATERIALS = ("brick", "tech", "slate")
POINT_ROLES = ("spawn", "player", "ammo", "health")
SIZE_GUARD = 250000            # features before the "this is huge" warning
FIT_BUILDING, FIT_MAP, FIT_MANUAL = 0, 1, 2
TARGET_BUILDING = 8.0          # world units a typical building should span
SPAN_CAP = 300.0               # max map span in world units (fit-building)
SAMPLE_CAP = 2000              # wall boxes sampled for the building median
VALIDATE_LIMIT = 50 * 1024 * 1024   # json.load() only below this file size
LOG_LIMIT = 1024 * 1024        # game log is trimmed back at this size
LOG_KEEP = 64 * 1024           # how much of the tail survives a trim
DEGREE_SHIFT = 10000.0         # pushes a local grid out of the engine's
                               # lon/lat detection window (+/-180, +/-90)


def default_python():
    """Interpreter hint: the running one if it looks like real Python."""
    exe = sys.executable or ""
    if os.path.basename(exe).lower().startswith("python"):
        return exe
    return "py -3" if os.name == "nt" else "python3"


def python_command(text):
    """Turn the interpreter field into an argv list (Windows paths safe).

    A whole path is used verbatim; anything else is split like a shell
    command line ("py -3", 'python "C:/Program Files/x.exe"').
    """
    text = (text or "").strip()
    if not text:
        return [default_python()]
    if os.path.isfile(text):
        return [text]
    try:
        parts = shlex.split(text, posix=(os.name != "nt"))
    except ValueError:
        parts = text.split()
    if os.name == "nt":
        parts = [p.strip('"') for p in parts]
    return parts or [default_python()]


def default_map_path():
    """Per-user export location - never a predictable shared /tmp name."""
    return os.path.join(os.path.expanduser("~"), "GeoDoom", "geodoom_map.geojson")


def game_log_path():
    """Log lives beside the plugin so it is easy to find."""
    return os.path.join(PLUGIN_DIR, "doom_arena_game.log")


def probe_flags():
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _clean(value):
    """Attribute value -> JSON-safe value (QGIS NULL becomes None)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = str(value)
    return None if text == "NULL" else text


def _tail(path, n=14):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


def _trim_log(path):
    """Bound the game log: past LOG_LIMIT keep only the last LOG_KEEP."""
    try:
        if os.path.getsize(path) <= LOG_LIMIT:
            return
        with open(path, "rb") as fh:
            fh.seek(-LOG_KEEP, os.SEEK_END)
            tail = fh.read()
        with open(path, "wb") as fh:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S").encode("ascii", "replace")
            fh.write(b"[GeoDoom] log trimmed " + stamp + b"\n" + tail)
    except OSError:
        pass


def _distance_area():
    """QGIS geodesy - ground metres, whatever the project CRS is."""
    project = QgsProject.instance()
    da = QgsDistanceArea()
    try:
        da.setSourceCrs(project.crs(), project.transformContext())
    except Exception:
        pass
    ell = project.ellipsoid() or ""
    if not ell or ell.upper() == "NONE":
        ell = "WGS84"
    try:
        da.setEllipsoid(ell)
    except Exception:
        da.setEllipsoid("WGS84")
    return da


def _metres_between(da, x0, y0, x1, y1):
    """Ground distance in metres between two map-CRS points (None if unknown)."""
    try:
        d = da.measureLine(QgsPointXY(x0, y0), QgsPointXY(x1, y1))
    except Exception:
        return None
    if d != d or d <= 0:                 # NaN or degenerate
        return None
    return float(d)


def _ground_size(da, geographic, x0, y0, x1, y1):
    """Ground size of a written-coordinate box.

    Metres for a geographic project (QGIS geodesy), map units for a
    projected one -- exactly the units the engine will divide by --cell.
    """
    if not geographic:
        return abs(x1 - x0), abs(y1 - y0)
    xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ew = _metres_between(da, x0, yc, x1, yc)
    ns = _metres_between(da, xc, y0, xc, y1)
    return (ew if ew else abs(x1 - x0)), (ns if ns else abs(y1 - y0))


def _median_footprint(sample_boxes, da, geographic):
    """Median wall footprint in ground units (0.0 if nothing sampled)."""
    if not sample_boxes:
        return 0.0
    sizes = [max(_ground_size(da, geographic, *box)) for box in sample_boxes]
    return float(statistics.median(sizes))


def compute_cell(bbox, sample_boxes, da, mode, manual_cell, geographic):
    """Choose the cell: ground units per world unit (the engine's --cell).

    Measured on the coordinates exactly as they will be written, in the
    units the engine will read them in.
    """
    unit = "m" if geographic else "map units"
    if mode == FIT_MANUAL:
        cell = float(manual_cell)
        return cell, "manual: 1 world unit = %.6g %s" % (cell, unit)
    if not bbox:
        return 1.0, "no measurable geometry: 1 world unit = 1 %s" % unit
    gw, gh = _ground_size(da, geographic, *bbox)
    span = max(gw, gh)
    if span <= 0:
        return 1.0, "degenerate extent: 1 world unit = 1 %s" % unit
    med = _median_footprint(sample_boxes, da, geographic)
    if mode == FIT_MAP:
        cell = span / 40.0
        return (cell,
                "fit map: 1 world unit = %.6g %s -> map spans 40 world "
                "units (buildings ~%.1f units)"
                % (cell, unit, med / cell if med else 0.0))
    # FIT_BUILDING: make a typical footprint playable, cap the span
    if med > 0:
        cell = med / TARGET_BUILDING
    else:
        cell = span / 40.0
        return (cell,
                "fit building: no measurable footprints, fell back to "
                "fit map (1 world unit = %.6g %s)" % (cell, unit))
    span_world = span / cell
    note = ("fit building: 1 world unit = %.6g %s -> buildings ~%g units, "
            "map spans %.1f units" % (cell, unit, TARGET_BUILDING, span_world))
    if span_world > SPAN_CAP:
        cell = span / SPAN_CAP
        note += (" (clamped: buildings shrink to ~%.1f units for the "
                 "%g-unit cap)" % (TARGET_BUILDING * SPAN_CAP / span_world,
                                   SPAN_CAP))
    return cell, note


def _shift_coords(obj, dx, dy):
    """Recursively shift a GeoJSON coordinates array (first two ordinates)."""
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (int, float)):
            out = list(obj)
            out[0] = obj[0] + dx
            out[1] = obj[1] + dy
            return out
        return [_shift_coords(v, dx, dy) for v in obj]
    return obj


def _shift_geometry(geom, dx, dy):
    """Move one GeoJSON geometry in place (any z values survive)."""
    if not isinstance(geom, dict):
        return
    if "coordinates" in geom:
        geom["coordinates"] = _shift_coords(geom["coordinates"], dx, dy)
    for sub in geom.get("geometries") or []:
        _shift_geometry(sub, dx, dy)


class DoomArenaDialog(QDialog):
    def __init__(self, iface, parent=None):
        super(DoomArenaDialog, self).__init__(parent)
        self.iface = iface
        self._busy = False
        self.setWindowTitle("GeoDoom - export map & play")
        self.resize(700, 720)
        self._build_ui()
        self.refresh_layers()
        crs = QgsProject.instance().crs().authid() or "unknown"
        self.log("ready - project CRS: %s" % crs)
        self.log("game log file: %s" % game_log_path())

    # ---- UI ----
    def _build_ui(self):
        root = QVBoxLayout(self)

        root.addWidget(QLabel("Vector layers to include "
                              "(walls come from polygons/lines, spawns from points):"))
        self.layer_list = QListWidget()
        self.layer_list.setSelectionMode(QListWidget.ExtendedSelection)
        root.addWidget(self.layer_list, 1)

        pick = QHBoxLayout()
        for label, slot in (("Select all", self.select_all),
                            ("Select none", self.select_none),
                            ("Refresh", self.refresh_layers)):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            pick.addWidget(btn)
        pick.addStretch(1)
        root.addLayout(pick)

        grid = QGridLayout()
        grid.addWidget(QLabel("Default wall material"), 0, 0)
        self.material_combo = QComboBox()
        self.material_combo.addItems(list(WALL_MATERIALS))
        grid.addWidget(self.material_combo, 0, 1)
        grid.addWidget(QLabel("Default point role"), 0, 2)
        self.role_combo = QComboBox()
        self.role_combo.addItems(["spawn (enemy)", "player (start)", "ammo", "health"])
        grid.addWidget(self.role_combo, 0, 3)

        grid.addWidget(QLabel("Scale in game"), 1, 0)
        self.fit_combo = QComboBox()
        self.fit_combo.addItems([
            "Fit typical building (playable at any zoom)",
            "Fit map (world spans ~40 units)",
            "Manual (cell size below)",
        ])
        self.fit_combo.setToolTip(
            "The game's player size is fixed, so the export must be scaled "
            "to it somehow.\n"
            "Fit typical building: a typical footprint spans %g world units, "
            "so buildings stay playable however far out you zoom - the map "
            "just gets bigger (capped at %g units across).\n"
            "Fit map: the whole export spans ~40 units - fine zoomed in, but "
            "buildings go paper-thin when zoomed far out.\n"
            "Manual: use the cell size below." % (TARGET_BUILDING, SPAN_CAP))
        self.fit_combo.currentIndexChanged.connect(self._fit_changed)
        grid.addWidget(self.fit_combo, 1, 1, 1, 3)

        grid.addWidget(QLabel("Cell size"), 2, 0)
        self.cell_spin = QDoubleSpinBox()
        self.cell_spin.setRange(1e-8, 1e8)
        self.cell_spin.setDecimals(6)
        self.cell_spin.setValue(1.0)
        self.cell_spin.setSuffix(" ground units / world unit")
        self.cell_spin.setToolTip(
            "How much ground - metres for a geographic project, map units for "
            "a projected one - makes one world unit (the engine's m/unit). "
            "Only used when scale is Manual.")
        self.cell_spin.setEnabled(False)
        grid.addWidget(self.cell_spin, 2, 1)
        grid.addWidget(QLabel("(ground per world unit)"), 2, 2, 1, 2)

        grid.addWidget(QLabel("Python (with pygame)"), 3, 0)
        self.python_edit = QLineEdit(default_python())
        self.python_edit.setToolTip("Interpreter used to run the game; needs pygame + numpy. "
                                    "Example: py -3   or   C:/Python311/python.exe")
        grid.addWidget(self.python_edit, 3, 1, 1, 2)
        test_btn = QPushButton("Test")
        test_btn.clicked.connect(self.test_python)
        grid.addWidget(test_btn, 3, 3)

        grid.addWidget(QLabel("Exported GeoJSON"), 4, 0)
        self.out_edit = QLineEdit(default_map_path())
        grid.addWidget(self.out_edit, 4, 1, 1, 2)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self.browse_out)
        grid.addWidget(browse_btn, 4, 3)

        grid.addWidget(QLabel("Reduce the export"), 5, 0)
        self.clip_check = QCheckBox("Clip to map canvas extent")
        self.clip_check.setChecked(True)
        self.clip_check.setToolTip("Only features touching the current map canvas are "
                                   "exported. Zoom to the area you want to play in.")
        grid.addWidget(self.clip_check, 5, 1)
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.0, 200.0)
        self.margin_spin.setValue(5.0)
        self.margin_spin.setSuffix(" % margin")
        grid.addWidget(self.margin_spin, 5, 2)
        self.sel_check = QCheckBox("Selected features only")
        self.sel_check.setToolTip("For layers that have a selection, export just the "
                                  "selected features.")
        grid.addWidget(self.sel_check, 5, 3)
        root.addLayout(grid)

        buttons = QHBoxLayout()
        self.play_btn = QPushButton("Export and Play")
        self.play_btn.setDefault(True)
        self.play_btn.clicked.connect(self.export_and_play)
        self.export_btn = QPushButton("Export only")
        self.export_btn.clicked.connect(self.export_only)
        log_btn = QPushButton("Open game log")
        log_btn.clicked.connect(self.open_log)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.play_btn)
        buttons.addWidget(self.export_btn)
        buttons.addWidget(log_btn)
        buttons.addStretch(1)
        buttons.addWidget(close_btn)
        root.addLayout(buttons)

        root.addWidget(QLabel("Log (this dialog stays open after launch so you can read it)"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(170)
        root.addWidget(self.log_view)

    def log(self, text):
        self.log_view.appendPlainText("[%s] %s" % (time.strftime("%H:%M:%S"), text))

    def _fit_changed(self, _index):
        self.cell_spin.setEnabled(self.fit_combo.currentIndex() == FIT_MANUAL)

    # ---- layer selection ----
    def refresh_layers(self):
        self.layer_list.clear()
        layers = [lyr for lyr in QgsProject.instance().mapLayers().values()
                  if isinstance(lyr, QgsVectorLayer)]
        layers.sort(key=lambda lyr: lyr.name().lower())
        for layer in layers:
            crs = layer.crs().authid() or "no CRS"
            item = QListWidgetItem("%s  -  %d features, %s"
                                   % (layer.name(), layer.featureCount(), crs))
            item.setData(Qt.UserRole, layer.id())
            self.layer_list.addItem(item)
            item.setSelected(True)
        self.log("%d vector layer(s) found" % len(layers))

    def select_all(self):
        for i in range(self.layer_list.count()):
            self.layer_list.item(i).setSelected(True)

    def select_none(self):
        self.layer_list.clearSelection()

    def selected_layers(self):
        registry = QgsProject.instance().mapLayers()
        ids = [self.layer_list.item(i).data(Qt.UserRole)
               for i in range(self.layer_list.count())
               if self.layer_list.item(i).isSelected()]
        return [registry[lid] for lid in ids if lid in registry]

    # ---- size guard ----
    def layer_filter_rect(self, layer, canvas_ext):
        """The canvas extent expressed in the layer's CRS (or None)."""
        if canvas_ext is None:
            return None
        project = QgsProject.instance()
        target = project.crs()
        if (layer.crs().isValid() and target.isValid() and layer.crs() != target):
            try:
                back = QgsCoordinateTransform(target, layer.crs(),
                                              project.transformContext())
                return back.transformBoundingBox(canvas_ext)
            except Exception:
                return None
        return QgsRectangle(canvas_ext)

    @staticmethod
    def _count_features(layer, rect, use_sel, cap):
        """Count features inside rect, stopping once past cap."""
        req = QgsFeatureRequest()
        if rect is not None:
            req.setFilterRect(rect)          # provider-side, spatial index
        source = layer.getSelectedFeatures(req) if use_sel else layer.getFeatures(req)
        n = 0
        for _feat in source:
            n += 1
            if n > cap:
                break
        return n

    def estimate(self):
        """Feature count for the size warning (INSIDE the clip extent)."""
        canvas_ext = self.clip_extent()
        total, rows = 0, []
        for layer in self.selected_layers():
            use_sel = (self.sel_check.isChecked()
                       and layer.selectedFeatureCount() > 0)
            rect = self.layer_filter_rect(layer, canvas_ext)
            if rect is None and not use_sel:
                n = layer.featureCount()
            else:
                n = self._count_features(layer, rect, use_sel, SIZE_GUARD)
            total += n
            rows.append((layer.name(), n))
            if total > SIZE_GUARD:
                break
        rows.sort(key=lambda r: -r[1])
        return total, rows

    def guard_size(self):
        """Warn (and let the user cancel) before exporting a monster map."""
        total, rows = self.estimate()
        if total <= SIZE_GUARD:
            return True
        top = ", ".join("%s (%s)" % (name, "{:,}".format(n)) for name, n in rows[:4])
        answer = QMessageBox.question(
            self, "GeoDoom",
            "The export area holds more than %s features - biggest: %s.\n\n"
            "A game map that big exports slowly and runs poorly. Zoom the "
            "map canvas in further (keep 'Clip to map canvas extent' on), "
            "or use 'Selected features only'.\n\n"
            "Export anyway?" % ("{:,}".format(SIZE_GUARD), top),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            self.log("export cancelled at the size warning")
            return False
        return True

    # ---- export ----
    def clip_extent(self):
        """Canvas extent grown by the margin (project CRS), or None."""
        if not self.clip_check.isChecked():
            return None
        ext = QgsRectangle(self.iface.mapCanvas().extent())
        margin = self.margin_spin.value()
        if margin > 0:
            ext.scale(1.0 + margin / 50.0)   # margin % per side
        return ext

    def export_map(self, path):
        """Two passes over the features, one write, flat memory.

        Pass 1 measures the extent and the wall footprints on the
        coordinates AS WRITTEN (project CRS); pass 2 streams the features
        to disk. Both passes hand the clip rect to the provider's spatial
        index (QgsFeatureRequest.setFilterRect), so a city-scale layer
        costs only what the clip keeps. The file keeps the project's real
        coordinates - see the UNITS note in the module docstring - except
        that a projected local grid is shifted out of the engine's lon/lat
        detection window.
        """
        project = QgsProject.instance()
        layers = self.selected_layers()
        if not layers:
            raise ValueError("No layers selected.")
        default_material = self.material_combo.currentText()
        default_role = POINT_ROLES[self.role_combo.currentIndex()]
        canvas_ext = self.clip_extent()
        geographic = bool(project.crs().isValid() and project.crs().isGeographic())
        da = _distance_area()
        stats = {"walls": 0, "points": 0, "skipped": 0, "outside": 0,
                 "features": 0}

        def open_source(layer):
            """Features inside the clip, via the provider's spatial index."""
            transform = None
            filter_ext = self.layer_filter_rect(layer, canvas_ext)
            if (layer.crs().isValid() and project.crs().isValid()
                    and layer.crs() != project.crs()):
                transform = QgsCoordinateTransform(
                    layer.crs(), project.crs(), project.transformContext())
            use_sel = (self.sel_check.isChecked()
                       and layer.selectedFeatureCount() > 0)
            req = QgsFeatureRequest()
            if filter_ext is not None:
                req.setFilterRect(filter_ext)      # spatial index, not a scan
            source = (layer.getSelectedFeatures(req) if use_sel
                      else layer.getFeatures(req))
            return source, transform, filter_ext

        # ---- pass 1: measure what the clip keeps -----------------------
        bbox = None                    # extent of everything written
        sample_boxes = []              # reservoir sample of wall footprints
        wall_seen = 0
        rng = random.Random(0)         # nosec B311 - sampling, not crypto
        for layer in layers:
            t0 = time.perf_counter()
            source, transform, filter_ext = open_source(layer)
            done = 0
            for feat in source:
                done += 1
                if done % 200 == 0:
                    QApplication.processEvents()
                geom = feat.geometry()
                if geom is None or geom.isNull() or geom.isEmpty():
                    continue
                if (filter_ext is not None
                        and not geom.boundingBox().intersects(filter_ext)):
                    continue
                if transform is not None:
                    try:
                        g = QgsGeometry(geom)
                        g.transform(transform)
                        geom = g
                    except Exception:
                        continue
                bb = geom.boundingBox()
                box = (bb.xMinimum(), bb.yMinimum(), bb.xMaximum(), bb.yMaximum())
                if bbox is None:
                    bbox = list(box)
                else:
                    bbox[0] = min(bbox[0], box[0])
                    bbox[1] = min(bbox[1], box[1])
                    bbox[2] = max(bbox[2], box[2])
                    bbox[3] = max(bbox[3], box[3])
                if (QgsWkbTypes.geometryType(geom.wkbType())
                        != QgsWkbTypes.PointGeometry):
                    wall_seen += 1
                    if len(sample_boxes) < SAMPLE_CAP:
                        sample_boxes.append(box)
                    else:
                        j = rng.randrange(wall_seen)
                        if j < SAMPLE_CAP:
                            sample_boxes[j] = box
            self.log("measured layer '%s' (%d features) in %.1f s"
                     % (layer.name(), done, time.perf_counter() - t0))
            QApplication.processEvents()

        if bbox is None:
            raise ValueError("No usable features. Check the clip extent, "
                             "the layer selections, and that the layers "
                             "have geometry.")

        # ---- scale + the one legitimate coordinate rewrite -------------
        cell, note = compute_cell(bbox, sample_boxes, da,
                                  self.fit_combo.currentIndex(),
                                  float(self.cell_spin.value()), geographic)
        stats["cell"], stats["cell_note"] = cell, note
        gw, gh = _ground_size(da, geographic, *bbox)
        stats["ground"] = (gw, gh)
        stats["unit"] = "m" if geographic else "map units"
        dx = dy = 0.0
        if not geographic and (abs(bbox[0]) <= 180.0 and abs(bbox[2]) <= 180.0
                               and abs(bbox[1]) <= 90.0 and abs(bbox[3]) <= 90.0):
            dx = dy = DEGREE_SHIFT
            self.log("projected local grid: coordinates shifted by +%g so "
                     "the engine cannot read them as lon/lat" % DEGREE_SHIFT)

        # ---- pass 2: stream the file ---------------------------------
        folder = os.path.dirname(path) or "."
        fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".geodoom_",
                                        suffix=".part")
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                handle.write('{"type": "FeatureCollection", "features": [')
                for layer in layers:
                    t0 = time.perf_counter()
                    source, transform, filter_ext = open_source(layer)
                    names = layer.fields().names()
                    use_sel = (self.sel_check.isChecked()
                               and layer.selectedFeatureCount() > 0)
                    done, written = 0, 0
                    for feat in source:
                        done += 1
                        if done % 200 == 0:
                            QApplication.processEvents()
                        geom = feat.geometry()
                        if geom is None or geom.isNull() or geom.isEmpty():
                            stats["skipped"] += 1
                            continue
                        if (filter_ext is not None
                                and not geom.boundingBox().intersects(filter_ext)):
                            stats["outside"] += 1
                            continue
                        if transform is not None:
                            try:
                                g = QgsGeometry(geom)
                                g.transform(transform)
                                geom = g
                            except Exception as exc:
                                self.log("reprojection failed on %s: %s"
                                         % (layer.name(), exc))
                                stats["skipped"] += 1
                                continue
                        try:
                            geo = json.loads(geom.asJson())
                        except Exception:
                            stats["skipped"] += 1
                            continue
                        if not isinstance(geo, dict):
                            stats["skipped"] += 1
                            continue
                        is_point = (QgsWkbTypes.geometryType(geom.wkbType())
                                    == QgsWkbTypes.PointGeometry)
                        props = {}
                        for name, value in zip(names, feat.attributes()):
                            val = _clean(value)
                            props[name] = val
                            low = name.lower()
                            if low in ("type", "kind"):
                                props["type"] = val
                            elif low in ("material", "mat"):
                                props["material"] = val
                        if is_point:
                            if props.get("type") in (None, ""):
                                props["type"] = default_role
                            stats["points"] += 1
                        else:
                            if props.get("material") in (None, ""):
                                props["material"] = default_material
                            stats["walls"] += 1
                        if dx or dy:
                            _shift_geometry(geo, dx, dy)
                        try:
                            text = json.dumps({"type": "Feature",
                                               "properties": props,
                                               "geometry": geo},
                                              allow_nan=False)
                        except ValueError:
                            stats["skipped"] += 1      # NaN/Inf coordinates
                            continue
                        # the comma is driven by the running total across
                        # ALL layers - a per-layer counter breaks the JSON
                        # as soon as two layers are exported.
                        if stats["features"]:
                            handle.write(",")
                        handle.write(text)
                        written += 1
                        stats["features"] += 1
                    self.log("layer '%s': %d read, %d written%s in %.1f s"
                             % (layer.name(), done, written,
                                " (selection only)" if use_sel else "",
                                time.perf_counter() - t0))
                    QApplication.processEvents()
                handle.write("]}")
                handle.flush()
            if stats["features"] == 0:
                raise ValueError("No usable features. Check the clip extent, "
                                 "the layer selections, and that the layers "
                                 "have geometry.")
            # the file is streamed by hand, so parse it before it replaces
            # the real map - a corrupt file would otherwise only surface as
            # a JSON error inside the game.
            if os.path.getsize(tmp_path) <= VALIDATE_LIMIT:
                with open(tmp_path, "r", encoding="utf-8") as fh:
                    json.load(fh)
                self.log("export JSON parsed")
            else:
                self.log("JSON check skipped (file above the %d MB limit)"
                         % (VALIDATE_LIMIT // (1024 * 1024)))
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
        os.replace(tmp_path, path)
        return stats

    def _export(self, path):
        folder = os.path.dirname(path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)
        t0 = time.perf_counter()
        stats = self.export_map(path)
        size = os.path.getsize(path) / 1e6
        cell = stats["cell"] or 1.0
        gw, gh = stats["ground"]
        self.log("scale: %s" % stats["cell_note"])
        self.log("map keeps the project's coordinates; engine cell %.6g %s "
                 "per world unit" % (cell, stats["unit"]))
        self.log("ground size: %.1f x %.1f %s" % (gw, gh, stats["unit"]))
        self.log("expected world: ~%.0f x ~%.0f units (the engine should agree)"
                 % (gw / cell, gh / cell))
        self.log("exported %d wall feature(s), %d point feature(s), %d skipped, "
                 "%d outside clip -> %s (%.1f MB, %.1f s total)"
                 % (stats["walls"], stats["points"], stats["skipped"],
                    stats["outside"], path, size, time.perf_counter() - t0))
        return stats

    # ---- actions ----
    def _start_export(self, what):
        """Re-entrancy guard: one export at a time."""
        if self._busy:
            self.log("%s ignored - an export is already running" % what)
            return False
        self._busy = True
        self.play_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        return True

    def _end_export(self):
        self._busy = False
        self.play_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

    def browse_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export map as GeoJSON",
            self.out_edit.text().strip() or default_map_path(),
            "GeoJSON (*.geojson *.json)")
        if path:
            self.out_edit.setText(path)

    def open_log(self):
        path = game_log_path()
        if not os.path.isfile(path):
            self.log("no game log yet at %s" % path)
            return
        try:
            if os.name == "nt":
                os.startfile(path)                          # nosec B606
            else:
                subprocess.Popen(["xdg-open", path])        # nosec B607
        except OSError as exc:
            self.log("could not open log: %s" % exc)

    def test_python(self):
        cmd = python_command(self.python_edit.text())
        code = ("import sys, pygame, numpy; print(sys.executable); "
                "print('pygame', pygame.version.ver, '| numpy', numpy.__version__)")
        try:
            probe = subprocess.run(cmd + ["-c", code], capture_output=True,
                                   text=True, timeout=60, **probe_flags())  # nosec B603
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.log("could not run %s: %s" % (" ".join(cmd), exc))
            return
        if probe.returncode == 0:
            self.log("OK - %s" % probe.stdout.strip().replace("\n", " | "))
        else:
            self.log("FAILED - %s" % (probe.stderr.strip() or probe.stdout.strip()))
            self.log("install with: %s -m pip install pygame numpy" % " ".join(cmd))

    def check_deps(self, cmd):
        """False only on a definite failure; a timeout means 'machine busy'."""
        try:
            probe = subprocess.run(cmd + ["-c", "import pygame, numpy"],
                                   capture_output=True, text=True, timeout=90,
                                   **probe_flags())        # nosec B603
        except subprocess.TimeoutExpired:
            self.log("dependency check timed out (machine busy?) - launching "
                     "anyway, the engine will report in the game log")
            return True
        except OSError as exc:
            self.log("could not run %s: %s" % (" ".join(cmd), exc))
            QMessageBox.warning(self, "GeoDoom",
                                "Could not run %s - check the Python path." % " ".join(cmd))
            return False
        if probe.returncode != 0:
            self.log("pygame/numpy check failed:\n%s"
                     % (probe.stderr.strip() or probe.stdout.strip()))
            self.log("install with: %s -m pip install pygame numpy" % " ".join(cmd))
            QMessageBox.warning(
                self, "GeoDoom",
                "That Python has no pygame + numpy.\nRun:  %s -m pip install pygame numpy"
                % " ".join(cmd))
            return False
        return True

    def launch(self, path, cell):
        cmd = python_command(self.python_edit.text())
        if not self.check_deps(cmd):
            return
        # The contract: the file holds the project's real coordinates and
        # --cell says what a world unit is worth on the ground (the engine's
        # "m/unit"). See the module docstring before touching this.
        game_log = game_log_path()
        _trim_log(game_log)                     # keep the log bounded
        args = cmd + [ENGINE_PATH, path, "--cell", "%.6g" % cell,
                      "--log", game_log]
        try:
            with open(game_log, "a", encoding="utf-8") as handle:
                handle.write("\n===== launch %s =====\n%s\n"
                             % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(args)))
            if os.name == "nt":
                # visible console so engine progress/errors are on screen
                subprocess.Popen(args, cwd=PLUGIN_DIR,           # nosec B603
                                 creationflags=getattr(subprocess,
                                                       "CREATE_NEW_CONSOLE", 0))
            else:
                with open(game_log, "ab") as sink:
                    subprocess.Popen(args, cwd=PLUGIN_DIR, stdout=sink,  # nosec B603
                                     stderr=subprocess.STDOUT)
        except OSError as exc:
            self.log("launch failed: %s" % exc)
            QMessageBox.warning(self, "GeoDoom", "Launch failed: %s" % exc)
            return
        self.log("launched: %s" % " ".join(args))
        self.log("game log: %s" % game_log)

        deadline = time.time() + 3.0
        while time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.15)
        self.log("--- game log tail ---")
        tail = _tail(game_log, 14)
        self.log(tail.strip() if tail.strip()
                 else "(log is empty: the engine has not written anything yet)")
        self.log("--- end ---  (dialog stays open; close it when you are done)")
        self.iface.messageBar().pushMessage(
            "GeoDoom", "Game launched - log: %s" % game_log,
            level=Qgis.Success, duration=8)

    def export_only(self):
        if not self._start_export("export"):
            return
        try:
            if not self.guard_size():
                return
            path = self.out_edit.text().strip() or default_map_path()
            self.out_edit.setText(path)
            try:
                stats = self._export(path)
            except ValueError as exc:
                QMessageBox.warning(self, "GeoDoom", str(exc))
            except OSError as exc:
                self.log("export failed: %s" % exc)
                QMessageBox.warning(self, "GeoDoom", "Export failed: %s" % exc)
            except Exception as exc:
                self.log("unexpected export failure: %s" % exc)
                self.log(traceback.format_exc(limit=8))
                QMessageBox.warning(self, "GeoDoom",
                                    "Unexpected export failure: %s\n"
                                    "The traceback is in the log pane." % exc)
            else:
                self.iface.messageBar().pushMessage(
                    "GeoDoom", "Map exported to %s (%s)" % (path, stats["cell_note"]),
                    level=Qgis.Success, duration=6)
        finally:
            self._end_export()

    def export_and_play(self):
        if not self._start_export("export"):
            return
        try:
            if not self.guard_size():
                return
            path = self.out_edit.text().strip() or default_map_path()
            self.out_edit.setText(path)
            self.log("export started - QGIS stays responsive, per-layer timing below")
            try:
                stats = self._export(path)
            except ValueError as exc:
                QMessageBox.warning(self, "GeoDoom", str(exc))
                return
            except OSError as exc:
                self.log("export failed: %s" % exc)
                QMessageBox.warning(self, "GeoDoom", "Export failed: %s" % exc)
                return
            except Exception as exc:
                self.log("unexpected export failure: %s" % exc)
                self.log(traceback.format_exc(limit=8))
                QMessageBox.warning(self, "GeoDoom",
                                    "Unexpected export failure: %s\n"
                                    "The traceback is in the log pane." % exc)
                return

            if not os.path.isfile(ENGINE_PATH):
                msg = "doom_arena.py not found next to the plugin (expected %s)" % ENGINE_PATH
                self.log(msg)
                QMessageBox.warning(self, "GeoDoom", msg)
                return
            self.launch(path, stats["cell"])
        finally:
            self._end_export()


class DoomArenaPlugin(object):
    def __init__(self, iface):
        self.iface = iface
        self.action = None

    def initGui(self):
        self.action = QAction("GeoDoom...", self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.iface.addPluginToMenu("&GeoDoom", self.action)
        self.iface.addToolBarIcon(self.action)

    def unload(self):
        if self.action is not None:
            self.iface.removePluginMenu("&GeoDoom", self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action = None

    def run(self):
        dialog = DoomArenaDialog(self.iface, self.iface.mainWindow())
        dialog.exec_()
