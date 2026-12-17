import json

from fastapi.testclient import TestClient

from benchmarks.least_effort import viewer


def test_read_only_trials(tmp_path, monkeypatch):
    monkeypatch.setattr(viewer, "DATA", tmp_path)
    client = TestClient(viewer.app)
    name = next(iter(viewer.CASES))
    url = f"/route/{name}/uniform8"
    assert client.get(url).status_code == 404
    assert client.post(url).status_code == 405
    for batch in ("matrix", "finish", "retry"):
        folder = tmp_path / batch / name / "uniform8" / name
        folder.mkdir(parents=True)
        summary = folder / "summary.json"
        summary.write_text("")
        assert client.get(url).status_code == 404
        summary.write_text(json.dumps([{"status": "done"}]))
        assert client.get(url).status_code == 404
        (folder / "routes.geojson").write_text(json.dumps({"batch": batch}))
        assert client.get(url).json() == {"batch": batch}
    summary.write_text(json.dumps([{"status": "error", "errors": ["failed"]}]))
    assert client.get(url).status_code == 404
    assert client.get("/catalog").json()[name]["uniform8"]["error"] == "failed"
