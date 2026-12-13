"""Calibration: several short runs with systematically varied cost weights.

KINDS names what one calibration varies: "weights" scales each cost weight (corridor-resource
calibration was retired with corridor mode in 4.0; see _archive/v3_corridor_mode). Each axis
moves by a power of two drawn from a seeded Latin hypercube, so variants spread evenly and
repeat exactly. Variant 0 is the current settings. Runs search the cheapest corridor only
(alternatives = false). The user picks the variant whose route looks best and adopts its values.
"""
from dataclasses import asdict, replace
import time
import numpy as np
from scipy.stats import qmc
from .planner import ESCALATE, find_routes
from .settings import Weights

KINDS = {"weights": tuple(asdict(Weights()))}
SPREAD = 1.5  # log2 multipliers span [-SPREAD, SPREAD]
# A short run that hits its time limit says nothing about a harder profile; only a proven absence of routes escalates.
CALIBRATION_ESCALATE = tuple(status for status in ESCALATE if status != "time_limit")


def _label(values):
    return " · ".join(f"{key.replace('_', ' ')} {value:g}" for key, value in values["weights"].items())


def variants(settings, kind):
    """Deterministic list of {index, label, multipliers, values}; baseline first, no duplicates.

    values holds exactly the settings the variant changes: {"weights": {...}}.
    """
    if kind not in KINDS:
        raise ValueError("Unknown calibration kind")
    axes = KINDS[kind]
    defaults, base = asdict(Weights()), asdict(settings.weights)
    count = settings.calibration_runs
    sample = qmc.LatinHypercube(d=len(axes), seed=0).random(max(count-1, 1))*2*SPREAD-SPREAD
    rows = [np.zeros(len(axes))]+list(sample[:count-1])
    found, seen = [], set()
    for row in rows:
        multipliers = dict(zip(axes, (round(float(v), 3) for v in row)))
        # A zero weight would stay zero under scaling; vary it around the default instead.
        values = {"weights": {key: base[key] if m == 0 else round((base[key] or defaults[key])*2**m, 4)
                              for key, m in multipliers.items()}}
        key = repr(sorted(values.items()))
        if key in seen:
            continue
        seen.add(key)
        found.append({"index": len(found), "label": "current settings" if not found else _label(values),
                      "multipliers": multipliers, "values": values})
    return found


def variant_settings(settings, variant):
    """The short calibration run for a variant: its values and calibration budget.

    Resolution stays as set; calibrate passes calibration_resolution_m to find_routes as a floor,
    applied after "auto" resolves, so a run is never sampled finer than the data.
    """
    values = dict(variant["values"])
    if "weights" in values:
        values["weights"] = Weights(**values["weights"])
    return replace(settings, use_roads=False, prefer_road_walking=False, walk_mapped_trails=False,
                   road_walk_blocked_ids=[], time_limit_s=settings.calibration_time_s, alternatives=False, **values).validate()


def calibrate(settings, kind, *, cancelled=lambda: False, progress=lambda x: None, publish=lambda x: None, session=None):
    settings.validate()
    began = time.monotonic()
    planned = variants(settings, kind)
    result = {"kind": "calibration", "calibrates": kind, "status": "running", "settings": settings.to_dict(), "variants": [],
              "note": "Short, coarse runs for comparing cost weights; re-run the chosen variant at full settings."}
    for variant in planned:
        if cancelled():
            result["status"] = "cancelled"
            break
        def step(info, index=variant["index"]):
            progress(info | {"variant": index+1, "variants": len(planned)})
        entry = dict(variant)
        result["variants"].append(entry)
        def publish_variant(run, entry=entry):
            entry["result"] = run
            publish(result)
        entry["result"] = find_routes(variant_settings(settings, variant), cancelled=cancelled, progress=step,
                                      publish=publish_variant, session=session,
                                      min_resolution_m=settings.calibration_resolution_m, escalate=CALIBRATION_ESCALATE)
        publish(result)
        if entry["result"]["status"] == "cancelled":
            result["status"] = "cancelled"
            break
    else:
        result["status"] = "valid" if any(v["result"]["status"] == "valid" for v in result["variants"]) else \
            (result["variants"][-1]["result"]["status"] if result["variants"] else "infeasible")
    result["total_s"] = time.monotonic()-began
    return result
