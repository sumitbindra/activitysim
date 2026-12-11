"""
The control address (app.py's make_api) on a stand-in for Modal: the run
checks, the budget and the run folders. Needs ``modal`` and ``fastapi``
installed (skipped otherwise); nothing is sent to Modal.

    python -m pytest modal_runs/test_app.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402


class FakeBackend:
    def __init__(self, root: Path):
        self.root = root
        self.spawned: list[dict] = []
        self.states: dict[str, str] = {}
        self.cancelled: list[str] = []

    def reload(self):
        pass

    def commit(self):
        pass

    def spawn_run(self, spec):
        call = f"fc-{len(self.spawned)}"
        self.spawned.append(spec)
        self.states[call] = "running"
        return call

    def spawn_prepare(self, code_ref, again, run_id):
        call = f"fc-{len(self.spawned)}"
        self.spawned.append({"prepare": code_ref, "again": again, "run_id": run_id})
        self.states[call] = "running"
        return call

    def call_state(self, call_id):
        return self.states[call_id]

    def cancel(self, call_id):
        self.cancelled.append(call_id)
        self.states[call_id] = "ended: cancelled"


@pytest.fixture
def client(tmp_path):
    backend = FakeBackend(tmp_path)
    c = TestClient(app.make_api(backend))
    c.backend = backend
    return c


def start(client, **kw):
    body = {"program": "asim_core", "households": 1000, "processes": 4, "memory_gib": 32, "max_hours": 1, **kw}
    return client.post("/runs", json=body)


def test_a_run_starts_with_its_defaults_and_is_listed(client):
    r = start(client, label="smoke")
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    assert "-asim_core-smoke-" in run_id
    spec = client.backend.spawned[0]
    assert spec["run_id"] == run_id and spec["cpu"] == 4 and spec["skims"] == "default"
    assert spec["code_ref"] == app.DEFAULT_CODE_REF and spec["data"] == "full" and spec["keep_outputs"]
    listed = client.get("/runs").json()
    assert [x["run_id"] for x in listed] == [run_id] and listed[0]["state"] == "queued"
    got = client.get(f"/runs/{run_id}").json()
    assert got["call"] == "running" and got["status"] is None


@pytest.mark.parametrize("body, message", [
    ({"program": "other"}, "program"),
    ({"processes": 0}, "processes"),
    ({"processes": 65}, "processes"),
    ({"memory_gib": 400}, "memory_gib"),
    ({"max_hours": 30}, "max_hours"),
    ({"cpu": 100}, "cpu"),
    ({"code_ref": "../x"}, "code_ref"),
    ({"skims": "bad"}, "skims"),
    ({"patches": ["x"]}, "patches is for 1.x"),
    ({"asim1_skims": "flipped"}, "asim1_skims is for 1.x"),
    ({"surprise": 1}, "unknown fields"),
])
def test_bad_runs_are_refused_and_start_nothing(client, body, message):
    r = start(client, **body)
    assert r.status_code == 400 and message in r.json()["detail"]
    assert client.backend.spawned == []


def test_1x_runs_take_their_own_settings(client):
    r = start(client, program="asim1", asim1_ref="all-prs-combined", asim1_skims="flipped",
              patches=["location_logsum_blocks"], explicit_chunk=2000)
    assert r.status_code == 200, r.text
    spec = client.backend.spawned[0]
    assert spec["asim1_ref"] == "all-prs-combined" and spec["patches"] == ["location_logsum_blocks"]
    assert spec["spawn"] is True and "skims" not in spec
    assert start(client, program="asim1", skims="flipped").status_code == 400


def test_the_budget_counts_finished_runs_by_their_time_and_others_at_their_limit(client, monkeypatch):
    monkeypatch.setattr(app, "BUDGET_USD", 10.0)
    rate = app.hourly_usd(4, 32, False)  # $0.44 an hour
    r1 = start(client, max_hours=10)  # reserves 10 hours
    assert r1.status_code == 200
    assert start(client, max_hours=13).status_code == 402  # 10 + 13 hours over $10
    run1 = r1.json()["run_id"]
    folder = client.backend.root / "runs" / run1
    (folder / "status.json").write_text(json.dumps({"state": "finished", "elapsed_s": 3600}))
    info = client.get("/info").json()["spending"]
    assert info["spent_usd"] == round(rate, 2) and info["reserved_usd"] == 0 and info["running"] == 0
    assert start(client, max_hours=13).status_code == 200  # 1 + 13 hours fits now


def test_a_run_killed_without_a_final_status_counts_at_its_last_time(client):
    run_id = start(client, max_hours=10).json()["run_id"]
    folder = client.backend.root / "runs" / run_id
    (folder / "status.json").write_text(json.dumps({"state": "running", "elapsed_s": 1800}))
    client.backend.states["fc-0"] = "ended: OutputExpiredError"
    s = client.get("/info").json()["spending"]
    assert s["running"] == 0 and s["reserved_usd"] == 0
    assert s["spent_usd"] == round(app.hourly_usd(4, 32, False) / 2, 2)


def test_at_most_max_running_at_once(client, monkeypatch):
    monkeypatch.setattr(app, "MAX_RUNNING", 2)
    assert start(client).status_code == 200
    assert start(client).status_code == 200
    assert start(client).status_code == 429


def test_files_logs_and_cancel(client):
    run_id = start(client).json()["run_id"]
    folder = client.backend.root / "runs" / run_id
    (folder / "summary.json").write_text(json.dumps({"exit": 0}))
    (folder / "log_tail.txt").write_text("line 1\nline 2\n")
    assert client.get(f"/runs/{run_id}/log").text == "line 1\nline 2\n"
    paths = [f["path"] for f in client.get(f"/runs/{run_id}/files").json()]
    assert "summary.json" in paths and "control.json" in paths
    assert json.loads(client.get(f"/runs/{run_id}/file", params={"path": "summary.json"}).content) == {"exit": 0}
    assert client.get(f"/runs/{run_id}/file", params={"path": "../../x"}).status_code == 404
    assert client.get("/runs/nope").status_code == 404
    assert client.post(f"/runs/{run_id}/cancel").status_code == 200
    assert client.backend.cancelled == ["fc-0"]
    assert json.loads((folder / "status.json").read_text())["state"] == "cancelled"


def test_prepare_data_is_a_run_too(client):
    r = client.post("/prepare-data")
    assert r.status_code == 200, r.text
    assert client.backend.spawned[0]["run_id"] == r.json()["run_id"]
    assert client.get("/runs").json()[0]["kind"] == "prepare"
