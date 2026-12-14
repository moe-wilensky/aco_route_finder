"""Calls into the optional native engine (`least_effort_native`)."""
import importlib

from .contract import EffortParams, Leg, Result, TerrainGrid
from .settings import Search

INSTALL = ".venv/bin/pip install ./src/least_effort_cpp"
# The native search's outcomes as contract statuses. exhausted_infeasible: no permitted path, and the
# source's or the goal's side is closed by barriers, grade or the grid's edge alone;
# exhausted_incomplete_coverage: no path on the grid as loaded, but both sides border cells without
# elevation, which may hide one.
STATUS = {"optimal": "optimal", "limit": "limit", "exhausted_infeasible": "infeasible",
          "exhausted_incomplete_coverage": "incomplete_coverage"}


def native():
    """The compiled module; imported on first use so the rest of the package works without it."""
    try:
        return importlib.import_module("least_effort_native")
    except ImportError as exc:
        raise RuntimeError(f"The least-effort native engine is not installed: run `{INSTALL}`") from exc


def available():
    try:
        native()
    except RuntimeError:
        return False
    return True


def checksum(grid: TerrainGrid):
    """Round-trip check of the terrain contract: the native side's view of the arrays."""
    return dict(native().checksum(grid.elevation, grid.mask))


def walk(grid: TerrainGrid, params: EffortParams, source, goal, search: Search | None = None):
    """Least-effort 8-neighbour walk from cell `source` to cell `goal` ((row, col)) off any network.

    One walk leg through the cell centres when the search proves the optimum; stats hold the native
    search's record (`search_status`, `limit`, `expanded`, `peak_bytes`, `runtime_s`) and the path's `cells`.
    """
    search = search or Search()
    out = native().walk(grid.elevation, grid.mask, grid.cell_m, params.reference_pace_m_per_min,
                        params.max_uphill_grade, params.max_downhill_grade, params.off_network_factor,
                        params.cross_slopes, params.cross_slope_factors, tuple(map(int, source)),
                        tuple(map(int, goal)), search.time_limit_s, search.max_expansions,
                        int(search.memory_limit_mb * 2**20))
    cells = [(int(r), int(c)) for r, c in out["cells"]]
    stats = {"search_status": out["status"], "limit": out["limit"] or None, "expanded": out["expanded"],
             "peak_bytes": out["peak_bytes"], "runtime_s": out["runtime_s"], "cells": cells}
    legs = [Leg("walk", [grid.centre(r, c) for r, c in cells], out["cost"], out["length_m"])] if cells else []
    return Result(STATUS[out["status"]], grid.crs, legs=legs, stats=stats)
