````markdown
# GeoDoom — a QGIS game plugin

Play a 2.5D raycasting shooter inside your own map data. GeoDoom exports the
vector layers you choose — building footprints, walls, any polygons and lines —
clipped to your current map canvas, measures the scale with QGIS geodesy, and
launches a bundled standalone engine (Python, pygame, numpy) in its own window,
so QGIS stays responsive.

> **Disclaimer** — GeoDoom is an independent, unofficial project; not affiliated
> with or endorsed by id Software or ZeniMax Media, and uses none of Doom's code,
> art or data. "Doom" is a trademark of id Software LLC / ZeniMax Media.

## Use

1. Zoom to the area you want to play and open the plugin.
2. Pick layers (optionally selected features only) and a scale mode: fit
   building (default), fit map, or manual ground units per world unit.
3. **Export and Play**. The dialog keeps timings, the scale line and the game
   log open after launch.

Point features tagged `player`, `spawn`, `ammo` or `health` become the player
start, enemy spawns and pickups; polygons and lines become walls, textured
by a `material` property (`brick`, `tech`, `slate`). Without any point features
the engine places everything itself.

## Requirements

QGIS 3.x (tested on 3.44) and a Python interpreter with `pygame` and `numpy`,
chosen in the dialog — **Test** verifies it.

## License

GPL-2.0-or-later. See `LICENSE` in this folder. Map data from OpenStreetMap:
© OpenStreetMap contributors (ODbL).
