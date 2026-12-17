from datetime import datetime, timedelta

from least_effort.trip_modes import classify, screen


def segment(step, seconds=10, spike=False, count=18):
    points = []
    for i in range(count):
        time = datetime(2020, 1, 1) + timedelta(seconds=i * seconds)
        lon = step * i + (1 if spike and i == 8 else 0)
        points.append(f'<trkpt lat="0" lon="{lon}"><time>{time.isoformat()}Z</time></trkpt>')
    return "<trkseg>" + "".join(points) + "</trkseg>"


def gpx(*segments):
    return ("<gpx><trk>" + "".join(segments) + "</trk></gpx>").encode()


def test_peak_across_segments_and_gps_spike():
    walk = segment(.0001, spike=True)
    assert classify(gpx(walk))[0] == "foot"
    assert classify(gpx(walk, segment(.001)))[0] == "other_or_mixed"
    assert classify(gpx(segment(.001, 100)))[2:] == (100, True)
    assert 3.9 < classify(gpx(segment(.001, 100)))[1] < 4.1


def test_missing_speed_evidence():
    for seconds in (0, 1, 200):
        assert classify(gpx(segment(.0001, seconds)))[0] == "unknown"
    assert classify(b"broken")[0] == "unknown"


def test_pool(tmp_path):
    for name in ("a.gpx", "b.GPX"):
        (tmp_path / name).write_bytes(gpx(segment(.0001)))
    (tmp_path / "car.gpx").write_bytes(gpx(segment(.001)))
    assert screen(tmp_path)["foot_pool"] == ["a.gpx"]


def test_questionable_is_advisory_and_counts_all_segments(tmp_path):
    for n in (499, 500, 501):
        (tmp_path / f"{n}.gpx").write_bytes(gpx(segment(.0001, count=250),
                                               segment(.0001, count=n-250)))
    report = screen(tmp_path)
    assert [r["questionable"] for r in report["records"]] == [False, True, False]
    assert "500.gpx" in report["foot_pool"]


def test_slow_sections_in_mixed_trip(tmp_path):
    (tmp_path / "ski.gpx").write_bytes(gpx(segment(.001), segment(.0001)))
    report = screen(tmp_path)
    assert not report["foot_pool"]
    assert report["partial_foot_pool"]["ski.gpx"] == [dict(segment=1, first=1, last=16)]
