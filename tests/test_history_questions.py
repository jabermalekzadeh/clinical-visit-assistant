import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, cloud_notes, history_qa, notes, patients
from clinical_assistant.note_model import ModelUnavailable


@pytest.fixture
def chart(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    a, b = [str(uuid4()) for _ in range(2)]
    for pid in (a, b):
        patients.create_patient(tmp_path, pid, "Same Fictional Name")
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        yield client, tmp_path, a, b


def visit(root, pid, day, *items, signed=True):
    directory = root / str(uuid4())
    patients.bind_visit(directory, pid)
    directory.mkdir()
    date = f"2026-03-{day:02d}T09:00:00+00:00"
    with patients.chart_database(root) as db:
        db.execute("UPDATE patient_visits SET visited_at=? WHERE visit_id=?", (date, directory.name))
    payload = {"draft": {"status": "signed" if signed else "draft", "signed_at": date,
                         "signed_by": "Fictional Reviewer", "items": [{"section": k, "text": v} for k, v in items]}}
    notes.write_json(directory / ("signed-note.json" if signed else "draft-note-llama.json"), payload)
    return directory.name


def ask(client, pid, question, current=None, model="llama", **args):
    return client.post(f"/api/patients/{pid}/history/ask", params={"provider": model},
                       json={"question": question, "current_visit_id": current, **args})


def test_search_chart_before_during_and_after_recording_and_then_in_the_next_visit(chart, monkeypatch):
    client, root, a, b = chart
    before = visit(root, a, 1, ("reported", "Tingling in the feet."))
    other = visit(root, b, 2, ("reported", "Other person's separate history."))
    current = visit(root, a, 3, ("reason", "New rash on the arms."), signed=False)
    monkeypatch.setattr(history_qa, "local_matches", lambda q, group, topic:
                        [s for s in group if ("rash" in q) == ("rash" in s["quote"])])
    for comparison in (None, str(uuid4()), current):
        found = ask(client, a, "When was tingling first mentioned?", comparison).json()
        assert found["status"] == "answered" and found["order"] == "first"
        assert [(s["visit_id"], s["section"], s["quote"]) for s in found["sources"]] == [
            (before, "reported", "Tingling in the feet.")]
        missing = ask(client, a, "Was a rash documented?", comparison).json()
        assert missing["sources"] == [] and missing["answer"] == history_qa.NOT_FOUND
    # Another visit can be filed while this recording still lives in the browser.
    visit(root, a, 6, ("reason", "A later signed visit."))
    live = ask(client, a, "What happened?", str(uuid4()), visit_started_at="2026-03-04T10:00:00+01:00").json()
    assert {s["visit_id"] for s in live["sources"]} == {before}
    assert ask(client, a, "What happened?", other).status_code == 404
    draft = json.loads((root / current / "draft-note-llama.json").read_text())
    draft["draft"]["status"] = "signed"
    notes.write_json(root / current / "signed-note.json", draft)
    assert ask(client, a, "Was a rash documented?", current).json()["status"] == "not_documented"
    assert ask(client, a, "Was a rash documented?").json()["sources"][0]["visit_id"] == current
    assert ask(client, a, "Was a rash documented?", before).json()["sources"] == []


def test_temporal_questions_use_visit_dates_and_a_named_visit_is_searched_on_its_own(chart, monkeypatch):
    client, root, a, _ = chart
    newest = visit(root, a, 5, ("reason", "Fictional wrist pain."))
    second = visit(root, a, 3, ("history", "Foot tingling has improved."))
    earliest = visit(root, a, 1, ("reason", "Foot tingling began recently."))
    monkeypatch.setattr(history_qa, "local_matches", lambda q, group, topic:
                        [s for s in group if "tingling" in s["quote"]])
    assert ask(client, a, "When did they first report foot tingling?").json()["sources"][0]["visit_id"] == earliest
    assert ask(client, a, "When was foot tingling most recently documented?").json()["sources"][0]["visit_id"] == second
    assert ask(client, a, "What about the tingling at the last visit?").json()["status"] == "not_documented"
    results = ask(client, a, "How did the tingling change over time?").json()["sources"]
    assert [s["visit_id"] for s in results] == [second, earliest]
    assert ask(client, a, "Was tingling documented at any previous visit?").json()["sources"] == results
    assert ask(client, a, "When was foot tingling most recently documented?", newest).json()["sources"][0]["visit_id"] == second


def test_cloud_sends_only_eligible_signed_text_and_uses_verified_quotes(chart, monkeypatch):
    client, root, a, b = chart
    v = visit(root, a, 1, ("history", "The patient denied nausea after meals."))
    visit(root, a, 2, ("reason", "Unsigned detail."), signed=False)
    current = visit(root, a, 3, ("reason", "Current visit detail."))
    visit(root, a, 4, ("reason", "Future visit detail."))
    visit(root, b, 1, ("reason", "Different chart detail."))
    original = (root / v / "signed-note.json").read_bytes()
    key = "test-fictional-history-key"
    selection = {"source": 1, "quote": "nausea after meals"}

    def respond(request):
        data = json.loads(request.data)
        assert key in request.get_header("Authorization") and key not in data["input"]
        assert "nausea after meals" in data["input"] and "Was nausea reported?" in data["input"]
        assert all(w not in data["input"] for w in (a, b, current, v, "Current visit detail", "Unsigned detail",
                                                    "Future visit detail", "Different chart detail", "Same Fictional Name"))
        assert data["store"] is False
        reply = json.dumps({"matches": [selection]})
        return BytesIO(json.dumps({"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": reply}]}]}).encode())

    monkeypatch.setattr(cloud_notes, "open_api_request", respond)
    def search():
        return ask(client, a, "Was nausea reported?", current, "openai", api_key=key)
    response = search()
    response.raise_for_status()
    assert response.json()["answer"] == "The patient denied nausea after meals."
    assert response.json()["sources"][0]["visit_id"] == v
    selection.update(source=2)
    assert search().status_code == 422
    selection.update(source=1, quote="had nausea every day")
    assert search().status_code == 422
    assert (root / v / "signed-note.json").read_bytes() == original
    assert key.encode() not in (root / "patients.sqlite3").read_bytes()


def test_unsupported_questions_empty_charts_and_provider_errors_are_distinct(chart, monkeypatch):
    client, root, a, _ = chart
    def offline(*args):
        raise ModelUnavailable("Model offline")
    monkeypatch.setattr(history_qa, "local_matches", offline)
    assert ask(client, a, "Any examination?").json()["status"] == "not_documented"
    assert ask(client, a, " ").status_code == 422
    assert ask(client, str(uuid4()), "Any changes?").status_code == 404
    endpoint = f"/api/patients/{a}/history/ask"
    assert client.post(endpoint, json={"question": "History?"}, headers={"Origin": "https://example.invalid"}).status_code == 403
    visit(root, a, 1, ("reason", "Foot tingling."), ("plan", "Consider a knee examination next time."))
    assert ask(client, a, "What examination was performed?").json()["status"] == "not_documented"
    assert ask(client, a, "When was the foot tingling documented?").status_code == 503


def test_recording_can_be_saved_while_a_question_is_running(chart, monkeypatch):
    client, root, a, _ = chart
    earlier = visit(root, a, 1, ("reason", "Foot tingling."))
    current = str(uuid4())
    started, release = Event(), Event()
    def pause(question, passages, topic):
        started.set()
        assert release.wait(5)
        return passages
    monkeypatch.setattr(history_qa, "local_matches", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(ask, client, a, "When was tingling first reported?", current)
        try:
            assert started.wait(5)
            saved = client.put(f"/api/visits/{current}/recording", params={"patient_id": a},
                               content=b"fictional captured audio", headers={"Content-Type": "audio/wav"})
            saved.raise_for_status()
        finally:
            release.set()
        assert pending.result().json()["sources"][0]["visit_id"] == earlier
    assert (root / current / "recording.wav").read_bytes() == b"fictional captured audio"


def test_body_site_and_proposed_procedures_require_support_in_the_signed_note(chart, monkeypatch):
    client, root, a, _ = chart
    visit(root, a, 1, ("reason", "Cold symptoms."), ("history", "Symptoms began three days ago."))
    visit(root, a, 2, ("reason", "Tingling in the fingers."), ("plan", "An X-ray was ordered."))
    monkeypatch.setattr(history_qa, "local_matches", lambda q, group, topic: group)
    assert ask(client, a, "Were pins and needles mentioned in the feet?").json()["sources"] == []
    assert ask(client, a, "What were the results of the X-ray?").json()["answer"] != "An X-ray was ordered."
    assert ask(client, a, "When were pins and needles first reported in the hands?").json()["answer"] == "Tingling in the fingers."
