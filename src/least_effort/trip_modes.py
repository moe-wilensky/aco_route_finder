"""Offline screening for a pooled hiking sample. Run with python -m least_effort.trip_modes."""
from collections import Counter, deque
from datetime import datetime
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

from pyproj import Geod


EARTH = Geod(ellps="WGS84")
FOOT_MAX_KMH = 12


def speeds(segment):
    """Peak candidates over at least 60 s. Smooth only densely sampled fixes."""
    recent = deque(maxlen=3)
    window = deque()
    for index, point in enumerate(segment.findall("{*}trkpt")):
        lon, lat = float(point.attrib["lon"]), float(point.attrib["lat"])
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("invalid coordinates")
        time = datetime.fromisoformat(point.findtext("{*}time") or "")
        if recent:
            dt = (time - recent[-1][0]).total_seconds()
            if dt == 0:
                continue
            if dt < 0:
                raise ValueError("time reversal")
            if dt > 180:
                window.clear()
                recent.clear()
        recent.append((time, lon, lat, index))
        if len(recent) < 3:
            continue
        t = recent[1][0]
        dense = all((b[0] - a[0]).total_seconds() <= 30 for a, b in pairwise(recent))
        xy = tuple(median(p[i] for p in recent) for i in (1, 2)) if dense else recent[1][1:3]
        end = recent[1][3]
        window.append((t, xy, dense, end))
        while (t - window[0][0]).total_seconds() >= 60:
            start, origin, origin_dense, first = window.popleft()
            duration = (t - start).total_seconds()
            speed = EARTH.inv(*origin, *xy)[2] * 3.6 / duration
            yield speed, duration, not (dense and origin_dense), first, end


def foot_sections(windows):
    """Inclusive zero-based point ranges. Fast overlapping windows take priority."""
    blocked_until = -1
    ranges = []
    for speed, _, _, first, end in windows:
        if speed > FOOT_MAX_KMH:
            blocked_until = end
            while ranges and ranges[-1][1] > first:
                ranges.pop()
        elif speed > 0 and first >= blocked_until:
            ranges.append((first, end))
    merged = []
    for first, end in ranges:
        if merged and first <= merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([first, end])
    return merged


def inspect_trip(data):
    count = None
    try:
        xml = data.decode("utf-8-sig")
        if "<!DOCTYPE" in xml:
            raise ValueError("document type")
        segments = ET.fromstring(xml).findall(".//{*}trkseg")
        count = sum(len(s.findall("{*}trkpt")) for s in segments)
        peaks, sections = [], []
        for index, segment in enumerate(segments):
            windows = list(speeds(segment))
            peaks.append(max((w[:3] for w in windows), default=None))
            for first, last in foot_sections(windows):
                sections.append(dict(segment=index, first=first, last=last))
    except (ET.ParseError, ValueError, KeyError, TypeError, OverflowError):
        return ("unknown", None, None, None), count, []
    peak, duration, sparse = max((v for v in peaks if v is not None), default=(None, None, None))
    if peak is not None and peak > FOOT_MAX_KMH:
        mode = "other_or_mixed"
    elif not peak or None in peaks:
        mode = "unknown"
    else:
        mode = "foot"
    return (mode, peak, duration, sparse), count, sections


def classify(data):
    return inspect_trip(data)[0]


def screen(folder):
    records = []
    seen = set()
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() != ".gpx" or not path.is_file():
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        (mode, peak, duration, sparse), count, sections = inspect_trip(data)
        records.append(dict(file=str(path.relative_to(folder)), sha256=digest,
                            points=count, questionable=count == 500,
                            foot_sections=sections if mode != "foot" else [],
                            mode=mode, peak_kmh=peak, peak_seconds=duration,
                            sparse_peak=sparse, duplicate=digest in seen))
        seen.add(digest)
    return dict(foot_max_kmh=FOOT_MAX_KMH, records=records,
                partial_foot_pool={r["file"]: r["foot_sections"] for r in records
                                   if r["foot_sections"] and not r["duplicate"]},
                foot_pool=[r["file"] for r in records if r["mode"] == "foot" and not r["duplicate"]])


if __name__ == "__main__":
    folder = Path("sample_routes")
    if not folder.is_dir():
        raise SystemExit("Missing sample_routes directory")
    report = screen(folder)
    output = Path(".trail-planner/least-effort/trip_modes.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(Counter(r["mode"] for r in report["records"]), len(report["foot_pool"]), "unique foot files")
