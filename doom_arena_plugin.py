# GeoDoom - play your QGIS map as a 2.5D level
# Copyright (C) 2026 T Alwyn-Clark G7JRD@HOTMAIL.COM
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

"""GeoDoom - QGIS plugin
======================================

Exports the vector layers you select to a single GeoJSON map and launches
the standalone 2.5D raycasting game (doom_arena.py, bundled beside this
file) on it.

GeoDoom is an independent, unofficial project. It is not affiliated with
or endorsed by id Software or ZeniMax Media, and uses none of Doom's code,
art or data. "Doom" is a trademark of id Software LLC / ZeniMax Media.

GeoJSON contract (the seam the engine reads)
-------------------------------------------
    polygons / linestrings -> wall segments (property "material":
                             brick | tech | slate)
    points                 -> player start / enemy spawns / pickups
                             (property "type": player | spawn | ammo | health)

Units contract (please preserve)
--------------------------------
    The exported GeoJSON keeps the project's real coordinates; the engine
    gets --cell in ground units per world unit (metres for a geographic
    project, map units for a projected one), measured with QGIS geodesy
    (QgsDistanceArea). The only rewrite: a projected local grid whose
    coordinates would look like lon/lat is shifted by +10000 so the engine
    cannot mistake it for a geographic map. The dialog logs "ground size"
    and "expected world" lines; the game log must agree with them.

Diagnostics
-----------
    Everything the game prints lands in doom_arena_game.log beside this
    file (trimmed to the last 64 KB past 1 MB). The dialog shows its tail
    after launch and stays open, so nothing is lost if the game dies.
"""

import errno
import json
import os
import random          # nosec B311 - reservoir sampling of footprints, not crypto
import shlex
import shutil
import statistics
import subprocess      # nosec B404 - argv lists only, never shell=True
import sys
import tempfile
import time
import traceback

from qgis.PyQt.QtCore import Qt, QUrl
from qgis.PyQt.QtGui import QDesktopServices, QFontDatabase
from qgis.PyQt.QtWidgets import (
    QAction, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)
from qgis.core import (
    Qgis, QgsCoordinateTransform, QgsDistanceArea, QgsFeatureRequest,
    QgsGeometry, QgsMessageLog, QgsPointXY, QgsProject, QgsRectangle,
    QgsVectorLayer, QgsWkbTypes,
)

PLUGIN_NAME = "GeoDoom"
LOG_TAB = "GeoDoom"

MATERIALS = ("brick", "tech", "slate")

FIT_BUILDING, FIT_MAP, FIT_MANUAL = 0, 1, 2
BUILDING_TARGET_UNITS = 8.0     # median building footprint, in world units
MAP_TARGET_UNITS = 40.0         # fit-map: the whole export spans this
MAX_SPAN_UNITS = 300.0          # fit-building: never let the map exceed this

COORD_SHIFT = 10000.0           # projected local grids that look like lon/lat

MAX_FEATURES_WARN = 100000      # size warning threshold (features inside clip)
SAMPLE_LIMIT = 200              # footprints sampled for the median
EVENT_BATCH = 200               # process Qt events every N features

LOG_TRIGGER_BYTES = 1024 * 1024
LOG_KEEP_BYTES = 64 * 1024

_HERE = os.path.dirname(os.path.abspath(__file__))
GAME_LOG_PATH = os.path.join(_HERE, "doom_arena_game.log")
ENGINE_PATH = os.path.join(_HERE, "doom_arena.py")


def game_log_path():
    return GAME_LOG_PATH


def default_map_path():
    """Per-user map file - no shared /tmp name any more."""
    return os.path.join(os.path.expanduser("~"), "GeoDoom", "geodoom_map.geojson")


def _trim_log(path):
    """Keep the game log bounded: past 1 MB keep the last 64 KB."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size < LOG_TRIGGER_BYTES:
        return
    try:
        with open(path, "rb") as fh:
            fh.seek(-LOG_KEEP_BYTES, os.SEEK_END)
            data = fh.read()
        nl = data.find(b"\n")
        if nl >= 0:
            data = data[nl + 1:]
        with open(path, "wb") as fh:
            fh.write(b"[geodoom: log trimmed - kept the last %d KB]\n"
                     % (LOG_KEEP_BYTES // 1024))
            fh.write(data)
    except OSError as exc:
        _log_warning("could not trim the game log (%s)" % exc)


# ----------------------------------------------------------- small helpers

def _log_warning(msg):
    QgsMessageLog.logMessage("GeoDoom: " + msg, LOG_TAB, Qgis.Warning)


_GEOM_WARNED = 0


def _warn_geom(exc):
    """Count measure/write transform failures; log the first few only."""
    global _GEOM_WARNED
    _GEOM_WARNED += 1
    if _GEOM_WARNED <= 5:
        _log_warning("skipping a feature whose geometry would not transform (%s)"
                     % exc)
        if _GEOM_WARNED == 5:
            _log_warning("further transform-failure messages suppressed")


def _distance_area(project):
    """QgsDistanceArea set up for the project (geodesy when the project says so)."""
    da = QgsDistanceArea()
    try:
        da.setSourceCrs(project.crs(), project.transformContext())
    except Exception as exc:        # PyQGIS raises its own non-standard types
        _log_warning("could not set the geodesy source CRS (%s); "
                     "ground distances may be planar-approximated" % exc)
    ell = project.ellipsoid() or ""
    if ell and ell.upper() != "NONE":
        try:
            da.setEllipsoid(ell)
        except Exception as exc:    # PyQGIS raises its own non-standard types
            _log_warning("could not set the ellipsoid %s (%s)" % (ell, exc))
    return da


def _xy(p, shift):
    return [p.x() + shift, p.y() + shift]


def material_for(key):
    return MATERIALS[sum(map(ord, key)) % len(MATERIALS)]


def point_type_for(feat):
    """Map the feature's own type/kind attribute onto the engine's set."""
    fields = {f.name().lower(): f.name() for f in feat.fields()}
    raw = ""
    for cand in ("type", "kind", "geodoom_type"):
        if cand in fields:
            raw = feat[fields[cand]]
            break
    v = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if v in ("player", "player_start", "playerstart", "start"):
        return "player"
    if v in ("ammo", "ammunition", "bullets"):
        return "ammo"
    if v in ("health", "medkit", "medical", "health_pack"):
        return "health"
    return "spawn"


def wall_feature(feat, geom, layer_name, shift):
    """One GeoJSON Feature whose geometry holds the wall ring(s)/path(s)."""
    paths = []
    if geom.type() == QgsWkbTypes.PolygonGeometry:
        if geom.isMultipart():
            polys = geom.asMultiPolygon()
        else:
            poly = geom.asPolygon()
            polys = [poly] if poly else []
        for one in polys:
            for ring in one:
                if len(ring) >= 2:
                    paths.append([_xy(p, shift) for p in ring])
    else:
        if geom.isMultipart():
            lines = geom.asMultiPolyline()
        else:
            line = geom.asPolyline()
            lines = [line] if line else []
        for line in lines:
            if len(line) >= 2:
                paths.append([_xy(p, shift) for p in line])
    if not paths:
        return None
    if len(paths) == 1:
        gjson = {"type": "LineString", "coordinates": paths[0]}
    else:
        gjson = {"type": "MultiLineString", "coordinates": paths}
    key = "%s#%s" % (layer_name, feat.id())
    return {"type": "Feature", "geometry": gjson,
            "properties": {"material": material_for(key)}}


def point_features(feat, geom, shift):
    """One GeoJSON Feature per point (multipoints expand)."""
    kind = point_type_for(feat)
    if geom.isMultipart():
        pts = geom.asMultiPoint()
    else:
        pt = geom.asPoint()
        pts = [pt] if pt else []
    out = []
    for pt in pts:
        out.append({"type": "Feature",
                    "geometry": {"type": "Point", "coordinates": _xy(pt, shift)},
                    "properties": {"type": kind}})
    return out


# ---------------------------------------------------------------- the dialog

class DoomArenaDialog(QDialog):

    def __init__(self, iface, parent=None):
        super(DoomArenaDialog, self).__init__(parent or iface.mainWindow())
        self.iface = iface
        self.project = QgsProject.instance()
        self._busy = False
        self._clip_ext = None
        self._extent = None
        self._samples = []
        self._seen = 0
        self._game_log_fh = None

        self.setWindowTitle("GeoDoom - play your map")
        self.resize(780, 640)

        root = QVBoxLayout(self)

        intro = QLabel(
            "GeoDoom turns the vector layers you tick below into a playable 2.5D "
            "level: polygons and lines become walls, points become spawns and "
            "pickups. Zoom the canvas to the area you want to play first.")
        intro.setWordWrap(True)
        root.addWidget(intro)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Vector layers"), 0, 0)
        self.layer_list = QListWidget()
        self.layer_list.setMinimumHeight(130)
        grid.addWidget(self.layer_list, 0, 1, 2, 2)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_layers)
        grid.addWidget(self.refresh_btn, 0, 3)

        self.clip_check = QCheckBox("Clip to map canvas extent (5% margin)")
        self.clip_check.setChecked(True)
        grid.addWidget(self.clip_check, 1, 3)

        self.sel_check = QCheckBox("Selected features only")
        self.sel_check.setToolTip("For layers with a selection, export just those.")
        grid.addWidget(self.sel_check, 2, 3)

        grid.addWidget(QLabel("Map file"), 3, 0)
        self.out_edit = QLineEdit(default_map_path())
        grid.addWidget(self.out_edit, 3, 1, 1, 2)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self.browse_out)
        grid.addWidget(browse_btn, 3, 3)

        grid.addWidget(QLabel("Python (game)"), 4, 0)
        self.py_edit = QLineEdit(sys.executable)
        self.py_edit.setToolTip(
            "The interpreter the game runs in. It needs pygame and numpy:\n"
            "    python3 -m pip install pygame numpy")
        grid.addWidget(self.py_edit, 4, 1, 1, 2)
        py_note = QLabel("needs: pip install pygame numpy")
        grid.addWidget(py_note, 4, 3)

        grid.addWidget(QLabel("Scale"), 5, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItem("fit typical building (default)", FIT_BUILDING)
        self.scale_combo.addItem("fit map (~40 units)", FIT_MAP)
        self.scale_combo.addItem("manual cell size", FIT_MANUAL)
        self.scale_combo.currentIndexChanged.connect(self.scale_changed)
        grid.addWidget(self.scale_combo, 5, 1)
        self.cell_spin = QDoubleSpinBox()
        self.cell_spin.setRange(0.01, 100000.0)
        self.cell_spin.setDecimals(3)
        self.cell_spin.setValue(4.0)
        self.cell_spin.setSuffix(" per world unit")
        self.cell_spin.setEnabled(False)
        grid.addWidget(self.cell_spin, 5, 2, 1, 2)

        root.addLayout(grid)

        buttons = QHBoxLayout()
        self.play_btn = QPushButton("Export and Play")
        self.play_btn.setDefault(True)
        self.play_btn.clicked.connect(self.export_and_play)
        buttons.addWidget(self.play_btn)
        self.export_btn = QPushButton("Export only")
        self.export_btn.clicked.connect(self.export_only)
        buttons.addWidget(self.export_btn)
        log_btn = QPushButton("Open game log")
        log_btn.clicked.connect(self.open_log)
        buttons.addWidget(log_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons.addWidget(close_btn)
        root.addLayout(buttons)

        self.log_pane = QPlainTextEdit()
        self.log_pane.setReadOnly(True)
        self.log_pane.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        root.addWidget(self.log_pane)

        self.refresh_layers()
        self.log("ready - project CRS: %s"
                 % (self.project.crs().authid() or "unknown"))
        self.log("game log file: %s" % game_log_path())

    # ------------------------------------------------------------ logging

    def log(self, msg):
        self.log_pane.appendPlainText("[%s] %s" % (time.strftime("%H:%M:%S"), msg))
        bar = self.log_pane.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ------------------------------------------------------------- layers

    def vector_layers(self):
        out = [lyr for lyr in self.project.mapLayers().values()
               if isinstance(lyr, QgsVectorLayer) and lyr.isValid()]
        out.sort(key=lambda lyr: lyr.name().lower())
        return out

    def refresh_layers(self):
        self.layer_list.clear()
        type_name = {
            QgsWkbTypes.PointGeometry: "point",
            QgsWkbTypes.LineGeometry: "line",
            QgsWkbTypes.PolygonGeometry: "polygon",
        }
        layers = self.vector_layers()
        for layer in layers:
            label = "%s   [%s]" % (
                layer.name(), type_name.get(layer.geometryType(), "vector"))
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, layer.id())
            item.setToolTip(layer.source())
            self.layer_list.addItem(item)
        self.log("%d vector layer(s) found" % len(layers))

    def selected_layers(self):
        out = []
        for i in range(self.layer_list.count()):
            item = self.layer_list.item(i)
            if item.checkState() != Qt.Checked:
                continue
            layer = self.project.mapLayer(item.data(Qt.UserRole))
            if layer is not None:
                out.append(layer)
        return out

    # ------------------------------------------------------------- clip

    def clip_extent(self):
        """Canvas extent in project CRS, 5% margin; None when clipping is off."""
        if not self.clip_check.isChecked():
            self._clip_ext = None
            return
        ext = QgsRectangle(self.iface.mapCanvas().extent())
        ext.scale(1.05)
        self._clip_ext = ext

    def _filter_rect_for(self, layer):
        """The clip extent in the layer's CRS, for setFilterRect."""
        if self._clip_ext is None:
            return None
        if not layer.crs().isValid() or layer.crs() == self.project.crs():
            return QgsRectangle(self._clip_ext)
        try:
            ct = QgsCoordinateTransform(self.project.crs(), layer.crs(),
                                        self.project.transformContext())
            return ct.transformBoundingBox(self._clip_ext)
        except Exception as exc:    # PyQGIS raises its own non-standard types
            _warn_geom(exc)
            return None             # full scan; the manual clip test still guards

    def _iter_layer(self, layer):
        transform = None
        if (layer.crs().isValid() and self.project.crs().isValid()
                and layer.crs() != self.project.crs()):
            transform = QgsCoordinateTransform(
                layer.crs(), self.project.crs(), self.project.transformContext())
        filter_ext = self._filter_rect_for(layer)
        use_sel = (self.sel_check.isChecked()
                   and layer.selectedFeatureCount() > 0)
        req = QgsFeatureRequest()
        if filter_ext is not None:
            req.setFilterRect(filter_ext)      # spatial index, not a full scan
        source = layer.getSelectedFeatures(req) if use_sel else layer.getFeatures(req)
        return source, transform, filter_ext

    # -------------------------------------------------- measure pass + guard

    def guard_size(self):
        """Measure pass: counts (for the size warning), extent and footprints."""
        self.clip_extent()
        self._extent = QgsRectangle()
        self._extent.setMinimal()
        self._samples = []
        self._seen = 0
        da = _distance_area(self.project)

        total = 0
        for layer in self.selected_layers():
            t0 = time.time()
            source, transform, filter_ext = self._iter_layer(layer)
            n = 0
            for feat in source:
                n += 1
                geom = feat.geometry()
                if geom is None or geom.isEmpty():
                    continue
                if transform is not None:
                    try:
                        g = QgsGeometry(geom)
                        g.transform(transform)
                        geom = g
                    except Exception as exc:    # one bad geometry, not a lost export
                        _warn_geom(exc)
                        continue
                bb = geom.boundingBox()
                if self._clip_ext is not None and not bb.intersects(self._clip_ext):
                    continue
                self._extent.combineExtentWith(bb)
                self._sample_size(da, geom, bb)
                if n % EVENT_BATCH == 0:
                    QApplication.processEvents()
            self.log("measured layer '%s' (%d features) in %.1f s"
                     % (layer.name(), n, time.time() - t0))
            total += n

        if total == 0:
            self.log("nothing to export inside the clip extent")
            QMessageBox.information(
                self, PLUGIN_NAME,
                "No features found. Tick some layers, or zoom the canvas to "
                "the area you want to export.")
            return False

        if total > MAX_FEATURES_WARN:
            ans = QMessageBox.question(
                self, PLUGIN_NAME,
                "About %d features are inside the clip extent. Very large maps "
                "export slowly and run slowly in the game.\n\nExport anyway?"
                % total,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                self.log("export cancelled at the size warning")
                return False
        return True

    def _sample_size(self, da, geom, bb):
        """Reservoir-sample wall footprints (bbox diagonal, ground units)."""
        if (geom.type() != QgsWkbTypes.PolygonGeometry
                and geom.type() != QgsWkbTypes.LineGeometry):
            return
        self._seen += 1
        try:
            size = da.measureLine(QgsPointXY(bb.xMinimum(), bb.yMinimum()),
                                  QgsPointXY(bb.xMaximum(), bb.yMaximum()))
        except Exception as exc:    # PyQGIS raises its own non-standard types
            _warn_geom(exc)
            return
        if size <= 0:
            return
        if len(self._samples) < SAMPLE_LIMIT:
            self._samples.append(size)
        else:
            j = random.randint(0, self._seen - 1)      # nosec B311 - sampling only
            if j < SAMPLE_LIMIT:
                self._samples[j] = size

    # ------------------------------------------------------------ the export

    def _export(self, path):
        t0 = time.time()
        stats = self.export_map(path)
        self.log("exported %d wall feature(s), %d point feature(s), %d skipped, "
                 "%d outside clip -> %s (%.1f MB, %.1f s total)"
                 % (stats["features"], stats["points"], stats["skipped"],
                    stats["outside"], path,
                    os.path.getsize(path) / (1024.0 * 1024.0), time.time() - t0))
        return stats

    def export_map(self, path):
        if self._extent is None or self._extent.isEmpty():
            raise ValueError("nothing to export - run the measure pass first")

        ext = self._extent
        project = self.project
        geographic = project.crs().isGeographic()

        # Would the engine read these coordinates as lon/lat? Then move them.
        shift = 0.0
        if (not geographic
                and abs(ext.xMinimum()) <= 180.0 and abs(ext.xMaximum()) <= 180.0
                and abs(ext.yMinimum()) <= 90.0 and abs(ext.yMaximum()) <= 90.0):
            shift = COORD_SHIFT
            self.log("projected local grid: coordinates shifted by +%g so the "
                     "engine does not read them as longitude/latitude" % shift)

        directory = os.path.dirname(path) or "."
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            # Stage BESIDE the map: os.replace is a same-filesystem rename, so a
            # staging file in /tmp could not be moved onto /home (Errno 18 EXDEV).
            fd, tmp = tempfile.mkstemp(prefix=".geodoom_", suffix=".geojson.part",
                                       dir=directory)
        except OSError as exc:
            _log_warning("could not stage in %s (%s); using the system temp dir"
                         % (directory, exc))
            fd, tmp = tempfile.mkstemp(prefix="geodoom_", suffix=".geojson")
        os.close(fd)

        walls = points = skipped = outside = 0
        first = True
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write('{"type": "FeatureCollection", "features": [')
                for layer in self.selected_layers():
                    lt = time.time()
                    source, transform, filter_ext = self._iter_layer(layer)
                    read = written = 0
                    for feat in source:
                        read += 1
                        geom = feat.geometry()
                        if geom is None or geom.isEmpty():
                            skipped += 1
                            continue
                        if transform is not None:
                            try:
                                g = QgsGeometry(geom)
                                g.transform(transform)
                                geom = g
                            except Exception as exc:    # one bad geometry, not a lost export
                                _warn_geom(exc)
                                skipped += 1
                                continue
                        bb = geom.boundingBox()
                        if self._clip_ext is not None and not bb.intersects(self._clip_ext):
                            outside += 1
                            continue

                        if geom.type() == QgsWkbTypes.PointGeometry:
                            parts = point_features(feat, geom, shift)
                            is_wall = False
                        else:
                            fdict = wall_feature(feat, geom, layer.name(), shift)
                            parts = [] if fdict is None else [fdict]
                            is_wall = True
                        if not parts:
                            skipped += 1
                            continue

                        wrote = 0
                        for fdict in parts:
                            try:
                                blob = json.dumps(fdict, allow_nan=False)
                            except ValueError:          # NaN/inf coordinates
                                skipped += 1
                                continue
                            if not first:
                                fh.write(",")
                            fh.write(blob)
                            first = False
                            wrote += 1
                        written += wrote
                        if is_wall:
                            walls += wrote
                        else:
                            points += wrote

                        if read % EVENT_BATCH == 0:
                            QApplication.processEvents()

                    self.log("layer '%s': %d read, %d written in %.1f s"
                             % (layer.name(), read, written, time.time() - lt))
                fh.write("]}")

            with open(tmp, encoding="utf-8") as fh:
                json.load(fh)                       # validate before replacing
            self.log("export JSON parsed")
            try:
                os.replace(tmp, path)
            except OSError as exc:
                if exc.errno != errno.EXDEV:        # staging on another filesystem
                    raise
                self.log("staging is on another filesystem - copying instead")
                shutil.move(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError as exc:
                    _log_warning("could not remove the staging file (%s)" % exc)
            raise

        # ------------------------------------------------------ scale / units
        da = _distance_area(project)
        cx, cy = ext.center().x(), ext.center().y()

        def safe_measure(a, b):
            try:
                d = da.measureLine(a, b)
            except Exception as exc:    # PyQGIS raises its own non-standard types
                _warn_geom(exc)
                return 0.0
            return d if d > 0 else 0.0

        mx = safe_measure(QgsPointXY(cx, cy), QgsPointXY(cx + 1.0, cy))
        my = safe_measure(QgsPointXY(cx, cy), QgsPointXY(cx, cy + 1.0))
        if mx <= 0 or my <= 0:
            mx = my = 1.0
        gw = safe_measure(QgsPointXY(ext.xMinimum(), cy),
                          QgsPointXY(ext.xMaximum(), cy))
        gh = safe_measure(QgsPointXY(cx, ext.yMinimum()),
                          QgsPointXY(cx, ext.yMaximum()))
        if gw <= 0 or gh <= 0:
            gw = ext.width() * mx
            gh = ext.height() * my
        meters_per_unit = (mx + my) / 2.0

        med = statistics.median(self._samples) if self._samples else 0.0
        span_m = max(gw, gh)
        mode = self.scale_combo.currentData()

        if mode == FIT_MAP:
            cell_m = span_m / MAP_TARGET_UNITS
            note = "fit map"
        elif mode == FIT_MANUAL:
            cell_m = self.cell_spin.value()
            note = "manual"
        else:
            cell_m = ((med / BUILDING_TARGET_UNITS) if med > 0
                      else (span_m / MAP_TARGET_UNITS))
            if span_m / cell_m > MAX_SPAN_UNITS:
                cell_m = span_m / MAX_SPAN_UNITS
            note = "fit building"
        if cell_m <= 0:
            cell_m = 1.0

        if geographic:
            cell_arg = cell_m
            unit_word = "m"
        else:
            cell_arg = cell_m / meters_per_unit
            unit_word = "map units"

        building_u = (med / cell_m) if med > 0 else 0.0
        span_u = span_m / cell_m

        if note == "fit building":
            self.log("scale: fit building: 1 world unit = %g %s -> buildings "
                     "~%.0f units, map spans %.1f units"
                     % (cell_arg, unit_word, building_u, span_u))
        elif note == "fit map":
            self.log("scale: fit map: 1 world unit = %g %s -> map spans ~%d "
                     "units, buildings ~%.1f units"
                     % (cell_arg, unit_word, int(round(span_u)), building_u))
        else:
            self.log("scale: manual: 1 world unit = %g %s -> map spans %.1f "
                     "units, buildings ~%.1f units"
                     % (cell_arg, unit_word, span_u, building_u))
        self.log("map keeps the project's coordinates; engine cell %g %s per "
                 "world unit" % (cell_arg, unit_word))
        self.log("ground size: %.1f x %.1f m" % (gw, gh))
        self.log("expected world: ~%d x ~%d units (the engine should agree)"
                 % (int(round(gw / cell_m)), int(round(gh / cell_m))))

        return {"features": walls, "points": points, "skipped": skipped,
                "outside": outside, "cell": cell_arg,
                "cell_note": "%s, 1 unit = %g %s" % (note, cell_arg, unit_word),
                "ground": (gw, gh), "unit": unit_word}

    # ---------------------------------------------------------- the actions

    def _start_export(self, what):
        if self._busy:
            self.log("an export is already running - wait for it to finish")
            return False
        self._busy = True
        for btn in (self.play_btn, self.export_btn, self.refresh_btn):
            btn.setEnabled(False)
        QApplication.processEvents()
        return True

    def _end_export(self):
        self._busy = False
        for btn in (self.play_btn, self.export_btn, self.refresh_btn):
            btn.setEnabled(True)
        QApplication.processEvents()

    def export_only(self):
        if not self._start_export("export"):
            return
        try:
            self.log("export started - QGIS stays responsive, per-layer timing below")
            if not self.guard_size():
                return
            path = self.out_edit.text().strip() or default_map_path()
            self.out_edit.setText(path)
            try:
                stats = self._export(path)
            except ValueError as exc:
                QMessageBox.warning(self, PLUGIN_NAME, str(exc))
                return
            except Exception as exc:
                self.log("unexpected export failure: %s" % exc)
                self.log(traceback.format_exc())
                QMessageBox.warning(self, PLUGIN_NAME, "Export failed: %s" % exc)
                return
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME, "Map exported to %s (%s)" % (path, stats["cell_note"]),
                level=Qgis.Success, duration=6)
        finally:
            self._end_export()

    def export_and_play(self):
        if not self._start_export("export"):
            return
        try:
            self.log("export started - QGIS stays responsive, per-layer timing below")
            if not self.guard_size():
                return
            path = self.out_edit.text().strip() or default_map_path()
            self.out_edit.setText(path)
            try:
                stats = self._export(path)
            except ValueError as exc:
                QMessageBox.warning(self, PLUGIN_NAME, str(exc))
                return
            except Exception as exc:
                self.log("unexpected export failure: %s" % exc)
                self.log(traceback.format_exc())
                QMessageBox.warning(self, PLUGIN_NAME, "Export failed: %s" % exc)
                return
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME, "Map exported to %s (%s)" % (path, stats["cell_note"]),
                level=Qgis.Success, duration=6)
            if not os.path.isfile(ENGINE_PATH):
                msg = ("doom_arena.py not found next to the plugin (expected %s)"
                       % ENGINE_PATH)
                self.log(msg)
                QMessageBox.warning(self, PLUGIN_NAME, msg)
                return
            self.launch(path, stats["cell"])
        finally:
            self._end_export()

    def browse_out(self):
        start = self.out_edit.text().strip() or default_map_path()
        path, _flt = QFileDialog.getSaveFileName(
            self, "GeoDoom map file", start, "GeoJSON (*.geojson)")
        if path:
            self.out_edit.setText(path)

    def scale_changed(self, _index):
        self.cell_spin.setEnabled(
            self.scale_combo.currentData() == FIT_MANUAL)

    # -------------------------------------------------------- the game process

    def python_bin(self):
        text = self.py_edit.text().strip()
        if not text:
            return sys.executable
        if os.path.isfile(text):
            return text                      # keeps C:\Program Files\... intact
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            return text[1:-1]
        try:
            parts = shlex.split(text, posix=(os.name != "nt"))
        except ValueError:
            parts = [text]
        return parts[0] if parts else sys.executable

    def check_deps(self, py):
        """The game needs pygame and numpy in the named interpreter."""
        try:
            rc = subprocess.call(      # nosec B603 - argv list; only runs `-c "import ..."`
                [py, "-c", "import pygame, numpy"], timeout=30)
        except subprocess.TimeoutExpired as exc:
            self.log("could not run %s: %s" % (py, exc))
            self.log("continuing anyway - a slow machine must not be blocked")
            return True
        except OSError as exc:
            self.log("could not run %s: %s" % (py, exc))
            QMessageBox.warning(
                self, PLUGIN_NAME,
                "Could not run the Python interpreter:\n%s\n\n%s" % (py, exc))
            return False
        if rc != 0:
            self.log("pygame and numpy are not importable in %s" % py)
            QMessageBox.warning(
                self, PLUGIN_NAME,
                "The game needs pygame and numpy in:\n%s\n\nInstall them with:\n"
                "  %s -m pip install pygame numpy" % (py, py))
            return False
        return True

    def launch(self, path, cell):
        py = self.python_bin()
        if not self.check_deps(py):
            return
        log_path = game_log_path()
        _trim_log(log_path)

        cmd = [py, ENGINE_PATH, path,
               "--cell", "%g" % cell, "--log", log_path]
        self.log("launched: " + " ".join(cmd))
        try:
            fh = open(log_path, "a", encoding="utf-8", errors="replace")
            fh.write("\n===== launch %s =====\n"
                     % time.strftime("%Y-%m-%d %H:%M:%S"))
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            if self._game_log_fh is not None:
                try:
                    self._game_log_fh.close()
                except OSError:
                    _log_warning("could not close the previous game log handle")
            self._game_log_fh = fh
            subprocess.Popen(      # nosec B603 - argv list; runs only the bundled engine
                cmd, stdout=fh, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.log("could not launch the game: %s" % exc)
            QMessageBox.warning(self, PLUGIN_NAME,
                                "Could not launch the game:\n%s" % exc)
            return
        self.log("game log: " + log_path)
        self._show_log_tail(log_path)

    def _show_log_tail(self, log_path, wait=3.0):
        end = time.time() + wait
        while time.time() < end:
            QApplication.processEvents()
            time.sleep(0.05)
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError as exc:
            self.log("could not read the game log: %s" % exc)
            return
        tail = lines[-40:]
        self.log("--- game log tail ---")
        if tail:
            self.log("\n".join(tail))
        self.log("--- end ---  (dialog stays open; close it when you are done)")

    def open_log(self):
        path = game_log_path()
        if not os.path.isfile(path):
            self.log("no game log yet at %s" % path)
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            self.log("could not open the game log in the system viewer")


# ------------------------------------------------------------ plugin entry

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
