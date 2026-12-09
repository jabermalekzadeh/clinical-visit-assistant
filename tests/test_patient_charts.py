from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, notes, patients


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    with TestClient(api.app, base_url="http://127.0.0.1") as session:
        yield session


def new_patient(client, name):
    response = client.put("/api/patients/" + str(uuid4()), json={"name": name})
    response.raise_for_status()
    return response.json()


def upload(client, visit_id, patient_id=None):
    params = {} if patient_id is None else {"patient_id": patient_id}
    return client.put(f"/api/visits/{visit_id}/recording", params=params, content=b"fictional recording",
                      headers={"Content-Type": "audio/wav"})


def prepare_draft(folder, reason):
    notes.write_json(folder / "transcript.json", {"visit_id": folder.name, "segments": [
        {"id": "turn-1", "start": 0, "end": 1, "speaker": "patient", "text": reason}
    ]})
    _, version = notes.transcript_snapshot(folder)
    notes.write_json(notes.note_file(folder, "llama"), {
        "status": "draft", "revision": 1, "edited": False, "source_version": version, "model": "fixture",
        "provider": "llama", "format_version": notes.NARRATIVE_VERSION,
        "items": [{"section": "reason", "text": reason, "source_ids": ["turn-1"], "id": "point-1"}]
    })
    return {"signer": "Fictional Reviewer", "revision": 1, "transcript_version": version}


def sign(client, visit_id, signature):
    response = client.post(f"/api/visits/{visit_id}/draft-note/sign?provider=llama", json=signature)
    response.raise_for_status()
    return response.json()["draft"]


def history(client, patient):
    response = client.get("/api/patients/" + patient["id"] + "/history")
    response.raise_for_status()
    return response.json()


def test_new_recording_requires_an_existing_chart_and_chart_creation_can_retry(client, tmp_path):
    assert client.get("/api/patients").json() == []
    visit, unknown = str(uuid4()), str(uuid4())
    assert upload(client, visit).status_code == 422
    assert upload(client, visit, unknown).status_code == 404
    assert not (tmp_path / visit).exists()
    url = "/api/patients/" + unknown
    assert client.put(url, json={"name": "  "}).status_code == 422
    assert client.put(url, json={"name": "Demo"}, headers={"Origin": "https://example.invalid"}).status_code == 403
    alice = new_patient(client, "  Alex Sample  ")
    assert alice["name"] == "Alex Sample"
    url = "/api/patients/" + alice["id"]
    assert client.put(url, json={"name": alice["name"]}).json() == alice
    assert client.put(url, json={"name": "Different Patient"}).status_code == 409
    assert client.get("/api/patients").json() == [alice]


def test_second_visit_shows_only_this_patients_signed_notes(client, tmp_path):
    first, other = (new_patient(client, "Alex Sample") for _ in range(2))
    assert first["chart_number"] != other["chart_number"]
    a1, b1, a2 = (str(uuid4()) for _ in range(3))
    for patient, visit, reason in [(first, a1, "First fictional visit."), (other, b1, "Separate fictional visit.")]:
        upload(client, visit, patient["id"]).raise_for_status()
        signature = prepare_draft(tmp_path / visit, reason)
        assert history(client, patient) == []
        sign(client, visit, signature)
    upload(client, a2, first["id"]).raise_for_status()
    followup = prepare_draft(tmp_path / a2, "Fictional follow-up.")
    assert client.get(f"/api/visits/{a2}/patient").json()["patient"] == first
    entries = history(client, first)
    assert [(e["visit_id"], e["reason"], e["signed_by"]) for e in entries] == [
        (a1, "First fictional visit.", "Fictional Reviewer")]
    assert [e["visit_id"] for e in history(client, other)] == [b1]
    signed = sign(client, a2, followup)
    with TestClient(api.app, base_url="http://127.0.0.1") as reopened:
        assert [e["visit_id"] for e in history(reopened, first)] == [a2, a1]
        assert reopened.get(f"/api/visits/{a2}/draft-note?provider=openai").json()["draft"] == signed


def test_old_signed_visit_is_linked_explicitly_without_editing_the_note(client, tmp_path):
    a, b = new_patient(client, "Case A"), new_patient(client, "Case B")
    visit = str(uuid4())
    folder = tmp_path / visit
    folder.mkdir()
    (folder / "recording.wav").write_bytes(b"fictional recording")
    sign(client, visit, prepare_draft(folder, "Earlier visit."))
    signature = (folder / "signed-note.json").read_bytes()
    endpoint = f"/api/visits/{visit}/patient"
    assert client.get(endpoint).json() == {"patient": None}
    assert history(client, a) == history(client, b) == []
    assert upload(client, visit).status_code == 200
    assert upload(client, visit, a["id"]).status_code == 409
    for _ in range(2):
        assert client.put(endpoint, json={"patient_id": a["id"]}).json() == {"patient": a}
    assert client.put(endpoint, json={"patient_id": b["id"]}).status_code == 409
    assert client.get(endpoint).json() == {"patient": a}
    assert [e["visit_id"] for e in history(client, a)] == [visit]
    assert history(client, b) == []
    assert (folder / "signed-note.json").read_bytes() == signature


def test_competing_uploads_and_retry_after_an_interruption_keep_one_owner(client, tmp_path):
    a, b = new_patient(client, "Case A"), new_patient(client, "Case B")
    visit = str(uuid4())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: upload(client, visit, p["id"]).status_code, [a, b]))
    assert sorted(results) == [200, 409]
    winner = [a, b][results.index(200)]
    assert client.get(f"/api/visits/{visit}/patient").json()["patient"] == winner
    assert upload(client, visit, winner["id"]).status_code == 200
    interrupted = str(uuid4())
    patients.bind_visit(tmp_path / interrupted, a["id"])  # Process stops before audio is published.
    assert history(client, a) == []
    assert upload(client, interrupted, b["id"]).status_code == 409
    assert upload(client, interrupted, a["id"]).status_code == 200
