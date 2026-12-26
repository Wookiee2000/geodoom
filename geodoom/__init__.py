"""Doom Arena - QGIS plugin entry point."""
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

def classFactory(iface):
    from .doom_arena_plugin import DoomArenaPlugin
    return DoomArenaPlugin(iface)
