import json
from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, cloud_notes, notes, patients, profiles
from clinical_assistant.note_model import ModelUnavailable


@pytest.fixture
def chart(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    patient, other = (str(uuid4()) for _ in range(2))
    for pid in (patient, other):
        patients.create_patient(tmp_path, pid, "Same Fictional Name")
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        yield client, patient, other, tmp_path


def visit(root, pid, *entries, signed=True):
    vid = str(uuid4())
    directory = root / vid
    patients.bind_visit(directory, pid)
    directory.mkdir()
    note = {"status": "signed" if signed else "draft", "signed_at": "2026-03-03T12:00:00+00:00",
            "signed_by": "Fictional Reviewer", "items": [{"section": k, "text": v} for k, v in entries]}
    notes.write_json(directory / ("signed-note.json" if signed else "draft-note-llama.json"), {"draft": note})
    return vid


def url(pid, suffix=""):
    return f"/api/patients/{pid}/profile" + suffix


def make(client, pid):
    r = client.post(url(pid, "/draft"), json={})
    r.raise_for_status()
    return r.json()


def body(draft, items=None):
    return {"draft_id": draft["id"], "revision": draft["revision"], "items": draft["items"] if items is None else items}


def test_empty_chart_and_unsigned_visits_never_generate_on_open(chart, monkeypatch):
    c, a, b, root = chart
    monkeypatch.setattr(profiles, "select_passages", lambda *args: pytest.fail("unexpected inference"))
    visit(root, a, ("reason", "Unsigned detail."), signed=False)
    visit(root, b, ("reason", "Another person's signed visit."))
    state = c.get(url(a)).json()
    assert state["visit_count"] == 0 and state["approved"] is state["draft"] is None
    assert list(state["sections"].values()) == ["Summary", "Allergies", "Medications", "Physical exams",
                                                 "Assessments", "Plan and follow-up"]
    assert c.post(url(a, "/draft"), json={}).status_code == 409
    assert c.get(url(str(uuid4()))).status_code == 404


def test_review_exact_wording_patient_scope_reopen_and_update(chart, monkeypatch):
    c, a, b, root = chart
    calls = []

    def select(sources, provider, key):
        calls.append([s["text"] for s in sources])
        return [(i, {"reason": "summary", "examination": "exams", "reported": "medications",
                     "history": "allergies"}[s["section"]]) for i, s in enumerate(sources, 1)]

    monkeypatch.setattr(profiles, "select_passages", select)
    v1 = visit(root, a, ("reason", "An itchy rash."), ("history", "Hives with penicillin."),
               ("reported", "Took cetirizine last night."), ("examination", "A faint rash was visible."))
    original = (root / v1 / "signed-note.json").read_bytes()
    other_visit = visit(root, b, ("reason", "Unrelated complaint."))
    visit(root, a, ("reason", "Unsigned complaint."), signed=False)
    d = make(c, a)["draft"]
    assert {s["visit_id"] for s in d["sources"]} == {v1}
    assert {p["section"] for p in d["items"]} == {"summary", "medications", "allergies", "exams"}
    assert make(c, a)["draft"] == d and len(calls) == 1
    wrong = [{**d["items"][0], "source_ids": [other_visit + "/0/0"]}]
    assert c.put(url(a, "/draft"), json=body(d, wrong)).status_code == 422
    assert c.post(url(b, "/approve"), json={**body(d), "signer": "Reviewer"}).status_code == 409
    corrected = [{**p, "text": "Reported an itchy rash."} if p["section"] == "summary" else p for p in d["items"]]
    saved = c.put(url(a, "/draft"), json=body(d, corrected)).json()["draft"]
    assert saved["revision"] == d["revision"] + 1 and saved["items"] == corrected
    assert c.put(url(a, "/draft"), json=body(d, corrected)).json()["draft"] == saved
    assert c.post(url(a, "/approve"), json={**body(d), "signer": "Reviewer"}).status_code == 409
    approval = {**body(saved), "signer": " Fictional Reviewer "}
    locked = c.post(url(a, "/approve"), json=approval).json()
    assert locked["draft"] is None
    approved = locked["approved"]
    assert approved["items"] == corrected and approved["approved_by"] == "Fictional Reviewer" and approved["approved_at"]
    assert c.post(url(a, "/approve"), json=approval).json() == locked
    assert make(c, a) == locked and len(calls) == 1
    assert c.get(url(b)).json()["approved"] is None
    with TestClient(api.app, base_url="http://127.0.0.1") as later:
        assert later.get(url(a)).json()["approved"] == approved
        v2 = visit(root, a, ("reason", "Follow-up for the rash."))
        update = make(later, a)
    assert calls[-1] == ["Follow-up for the rash."]
    assert update["approved"] == approved and update["draft"]["items"][:len(corrected)] == corrected
    assert update["draft"]["items"][-1]["source_ids"] == [v2 + "/0/0"]
    assert (root / v1 / "signed-note.json").read_bytes() == original


def test_new_source_or_concurrent_review_prevents_stale_approval(chart, monkeypatch):
    c, a, _, root = chart
    visit(root, a, ("reason", "First reason."))
    monkeypatch.setattr(profiles, "select_passages", lambda *args: [])
    d = make(c, a)["draft"]
    assert c.post(url(a, "/approve"), json={**body(d, []), "signer": "Reviewer"}).status_code == 422
    visit(root, a, ("reason", "Another signed visit."))
    assert c.post(url(a, "/approve"), json={**body(d), "signer": "Reviewer"}).status_code == 409

    def new_note_during_inference(*args):
        visit(root, a, ("reason", "Arrives during generation."))
        return []

    monkeypatch.setattr(profiles, "select_passages", new_note_during_inference)
    assert c.post(url(a, "/draft"), json={}).status_code == 409
    assert c.get(url(a)).json()["draft"] == d

    def fail(*args):
        raise ModelUnavailable("Model offline")

    monkeypatch.setattr(profiles, "select_passages", fail)
    assert c.post(url(a, "/draft"), json={}).status_code == 503
    assert c.get(url(a)).json()["draft"] == d


def test_cloud_receives_only_selected_signed_passages_and_validates_references(chart, monkeypatch):
    c, a, b, root = chart
    v = visit(root, a, ("reason", "Dry skin."), ("history", "Develops hives after penicillin."))
    visit(root, a, ("reason", "Unsaved suspicion."), signed=False)
    visit(root, b, ("reason", "Separate chart."))
    bad = True

    def respond(request):
        payload = json.loads(request.data)
        assert "Dry skin." in payload["input"] and "hives after penicillin" in payload["input"]
        assert all(t not in payload["input"] for t in (a, v, "Same Fictional Name", "Unsaved suspicion", "Separate chart"))
        assert payload["store"] is False
        answer = {"items": [{"section": "allergies", "source": 15 if bad else 2}]}
        return BytesIO(json.dumps({"status": "completed", "output": [{"type": "message",
            "content": [{"type": "output_text", "text": json.dumps(answer)}]}]}).encode())

    monkeypatch.setattr(cloud_notes, "open_api_request", respond)
    endpoint = url(a, "/draft?provider=openai")
    options = {"api_key": "test-profile-key"}
    assert c.post(endpoint, json=options, headers={"Origin": "https://example.invalid"}).status_code == 403
    assert c.post(endpoint, json=options).status_code == 422
    assert c.get(url(a)).json()["draft"] is None
    bad = False
    answer = c.post(endpoint, json=options)
    answer.raise_for_status()
    d = answer.json()["draft"]
    assert d["provider"] == "openai" and len(d["items"]) == 2
    assert b"test-profile-key" not in (root / "patients.sqlite3").read_bytes()


def test_model_cannot_promote_an_unrelated_sentence_to_a_medication_allergy_or_exam(chart, monkeypatch):
    c, a, _, root = chart
    visit(root, a, ("reason", "Tingling in both hands."), ("history", "Walking improves the symptoms."),
          ("history", "Rash with fever."), ("history", "Symptoms started three days ago."),
          ("history", "Her mother has a penicillin allergy."), ("plan", "Watch for hives after penicillin."),
          ("plan", "Take a short break every half hour."),
          ("plan", "Consider a physical examination next time."))
    monkeypatch.setattr(profiles, "select_passages", lambda src, *args:
                        [(i, s) for i in range(1, len(src) + 1) for s in ("exams", "medications", "allergies")])
    d = make(c, a)["draft"]
    assert {p["section"] for p in d["items"]} == {"summary"}


def test_prior_use_and_stopped_drugs_keep_the_original_status(chart, monkeypatch):
    c, a, _, root = chart
    visit(root, a, ("history", "Took cetirizine last night."), ("history", "Stopped taking loratadine last week."),
          ("history", "Gets hives after penicillin."), ("history", "No known food allergies."))
    monkeypatch.setattr(profiles, "select_passages", lambda *args: [])
    entries = make(c, a)["draft"]["items"]
    assert [i["text"] for i in entries if i["section"] == "medications"] == [
        "Took cetirizine last night.", "Stopped taking loratadine last week."]
    assert [i["text"] for i in entries if i["section"] == "allergies"] == [
        "Gets hives after penicillin.", "No known food allergies."]


def test_model_change_replaces_only_an_unedited_draft(chart, monkeypatch):
    c, a, _, root = chart
    visit(root, a, ("reason", "First reason."))
    monkeypatch.setattr(profiles, "select_passages", lambda *args: [])
    original = make(c, a)["draft"]
    endpoint = url(a, "/draft?provider=openai")
    options = {"replace_draft_id": original["id"]}
    replaced = c.post(endpoint, json=options).json()["draft"]
    assert replaced["provider"] == "openai" and replaced["id"] != original["id"]
    assert c.post(endpoint, json=options).json()["draft"] == replaced
    edited = [{**replaced["items"][0], "text": "Reviewed first reason."}]
    c.put(url(a, "/draft"), json=body(replaced, edited)).raise_for_status()
    assert c.post(url(a, "/draft?provider=llama"), json={"replace_draft_id": replaced["id"]}).status_code == 409
    assert c.get(url(a)).json()["draft"]["items"] == edited
