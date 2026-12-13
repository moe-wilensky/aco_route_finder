"""Audit cached MPAR geometry and classification without contacting a provider."""
from collections import Counter
import json
from pathlib import Path
import argparse
from aco_router.geodata import LAYERS
from aco_router.road_walking import attributes, policy
from aco_router.roads import vehicle
from aco_router.settings import Settings


def audit(directory):
    seen = {}
    duplicate = conflicts = missing = files = 0
    for path in sorted(Path(directory).glob("*.json")):
        data = json.loads(path.read_text())
        if not isinstance(data,dict) or data.get("layer") != LAYERS["roads"]:
            continue
        files += 1
        for feature in data["features"]:
            p = feature["properties"]
            key = p.get("DIGITAL_ROAD_ATLAS_LINE_ID")
            if key is None:
                missing += 1
                continue
            if key in seen:
                duplicate += 1
                conflicts += int(seen[key]["geometry"] != feature["geometry"] or
                                 attributes(seen[key]["properties"]) != attributes(p))
            seen[key] = feature
    s = Settings(prefer_road_walking=True,walk_mapped_trails=True,walk_skid_tracks=True)
    props = [f["properties"] for f in seen.values()]
    return dict(files=files,unique=len(seen),duplicate=duplicate,conflicts=conflicts,missing=missing,
                geometry=Counter((f["geometry"] or {}).get("type","missing") for f in seen.values()),
                classifications=Counter("/".join(attributes(p)) for p in props),
                eligible_drive=sum(bool(vehicle(p,s)) for p in props),
                walking=Counter((policy(p,s) or ("excluded",))[0] for p in props))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers",default=".trail-planner/layers")
    print(json.dumps(audit(parser.parse_args().layers),indent=2))
