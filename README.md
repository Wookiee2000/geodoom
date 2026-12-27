# GeoDoom

Turn the vector layers of a QGIS project into a playable 2.5D first-person
level: export what your map canvas shows, then walk around your own city.

GeoDoom is an independent, unofficial project. It is not affiliated with or
endorsed by id Software or ZeniMax Media, and uses none of Doom's code, art
or data. "Doom" is a trademark of id Software LLC / ZeniMax Media.

## Install

Copy the `geodoom` folder into your QGIS profile's `python/plugins/`
directory and enable "GeoDoom" in the Plugin Manager. The game runs in a
detached Python process (never inside QGIS's Qt loop) and needs
`pygame` and `numpy` in the interpreter you name in the dialog:

    python3 -m pip install pygame numpy

## Use

1. Zoom the map canvas to the area you want to play in.
2. Open GeoDoom, pick the vector layers (polygons/lines become walls,
   points become spawns/pickups), and press "Export and Play".

By default only features touching the canvas are exported ("Clip to map
canvas extent", 5% margin). The scale modes decide how big things are in
game: "fit typical building" (default) keeps buildings playable at any zoom,
"fit map" fits the whole export into ~40 world units, "manual" takes the
cell size. Around 1:1000 zoom and closer is comfortably playable; zoomed far
out the map simply holds many more walls and gets slower.

## Units contract (please preserve)

The exported GeoJSON keeps the project's real coordinates; the engine gets
`--cell` in ground units per world unit (metres for a geographic project,
map units for a projected one), measured with QGIS geodesy. The only
rewrite: a projected local grid whose coordinates would look like lon/lat
is shifted by +10000. The plugin dialog logs `ground size` and
`expected world`; the engine log should agree with it. See the module
docstring in `doom_arena_plugin.py` before changing anything here.

## Diagnostics

Game output goes to `doom_arena_game.log` beside the plugin (trimmed to the
last 64 KB past 1 MB). The dialog shows its tail after launch and stays
open.

## Development checks

    python3 -m pip install bandit flake8
    bandit -r . -f screen
    flake8 --max-line-length=100 doom_arena_plugin.py doom_arena.py

Bandit is expected to find **no** issues: every remaining sensitive call
carries a `# nosec` annotation naming the test it vetoes and the reason.
If bandit reports anything not listed below, it is a real finding — fix it
before release.

### Vetted bandit annotations
