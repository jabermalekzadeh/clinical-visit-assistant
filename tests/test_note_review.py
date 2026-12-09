import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, cloud_notes, notes
from clinical_assistant.note_model import ModelUnavailable, NarrativeItem


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    visit = tmp_path / str(uuid4())
    visit.mkdir()
    rows = [("patient", "My fingers tingle after typing."), ("doctor", "Imagine touching each fingertip."),
            ("doctor", "Do the finger tips feel the same?"), ("patient", "Okay, I'm feeling the same.")]
    doc = {"visit_id": visit.name, "segments": [
        {"id": f"turn-{i}", "speaker": who, "text": words, "start": float(i), "end": i + .8}
        for i, (who, words) in enumerate(rows, 1)]}
    notes.write_json(visit / "transcript.json", doc)
    _, digest = notes.transcript_snapshot(visit)
    for provider in (None, "openai", "llama"):
        point = {"id": "entry-1", "section": "reason" if provider else "reported",
                 "text": "Tingling after typing.", "source_ids": ["turn-1"]}
        note = {"status": "draft", "revision": 1, "source_version": digest, "model": provider or "local",
                "edited": False, "items": [point]}
        if provider:
            note.update(provider=provider, format_version=notes.NARRATIVE_VERSION)
        notes.write_json(notes.note_file(visit, provider), note)
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        yield client, "/api/visits/" + visit.name + "/draft-note", visit, {"revision": 1, "transcript_version": digest}


def test_cloud_proposal_accept_repeat_and_sign_one_immutable_visit(recorder, monkeypatch):
    client, base, visit, version = recorder
    url = lambda action="": base + action + "?provider=openai"
    original = client.get(url()).json()["draft"]
    sent = []

    def respond(req):
        assert (req.get_method(), req.full_url) == ("POST", "https://api.openai.com/v1/responses")
        assert req.get_header("Authorization") == "Bearer test-request-only-key"
        sent.append(json.loads(req.data))
        item = {"section": "history", "text": "The fingertips felt the same.", "sources": [3]}
        result = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps({"items": [item]})}]}]}
        return BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(cloud_notes, "open_api_request", respond)
    instruction = "Add the fingertip response."
    new = {**version, "section": "history", "instruction": instruction, "api_key": "test-request-only-key"}
    assert client.post(url("/corrections"), json=new, headers={"Origin": "https://example.invalid"}).status_code == 403
    generated = client.post(url("/corrections"), json=new)
    generated.raise_for_status()
    draft = generated.json()["draft"]
    assert draft["items"] == original["items"] and draft["status"] == "draft"
    p = draft["proposal"]
    assert p["point"]["source_ids"] == ["turn-2", "turn-3", "turn-4"]
    assert "asked to imagine touching each fingertip" in p["point"]["text"]
    assert "I'm feeling the same" in p["point"]["text"]
    assert p["point"]["evidence"][-1]["start"] == 4
    assert client.get(url()).json()["draft"] == draft
    assert sent[0]["store"] is False and instruction in sent[0]["input"] and visit.name not in sent[0]["input"]
    assert "test-request-only-key" not in notes.note_file(visit, "openai").read_text()
    pending = {**version, "revision": draft["revision"]}
    assert client.post(url("/sign"), json={**pending, "signer": "Fictional Reviewer"}).status_code == 409
    assert client.put(url(), json={**pending, "changes": {}}).status_code == 409
    assert client.post(url("/corrections"), json={**new, **pending}).status_code == 409 and len(sent) == 1
    choice = {**pending, "proposal_id": p["id"], "decision": "accept"}
    assert client.post(url("/corrections/decision"), json={**choice, "proposal_id": "wrong"}).status_code == 409
    accepted = client.post(url("/corrections/decision"), json=choice).json()["draft"]
    assert accepted["items"] == [original["items"][0], p["point"]]
    assert accepted["edited"] and accepted["status"] == "draft" and "proposal" not in accepted
    assert client.post(url("/corrections/decision"), json=choice).status_code == 409
    latest = {**version, "revision": accepted["revision"]}
    assert client.post(url("/sign"), json={**latest, "signer": " "}).status_code == 422
    assert client.post(url("/sign"), json={**version, "signer": "Fictional Reviewer"}).status_code == 409
    response = client.post(url("/sign"), json={**latest, "signer": "  Fictional Reviewer  "})
    response.raise_for_status()
    final = response.json()["draft"]
    assert (final["status"], final["signed_by"], final["revision"]) == ("signed", "Fictional Reviewer", accepted["revision"])
    assert datetime.fromisoformat(final["signed_at"]).utcoffset().total_seconds() == 0
    assert final["items"] == accepted["items"] and (visit / "signed-note.json").stat().st_mode & 0o077 == 0
    path = visit / "transcript.json"
    transcript = notes.read_json(path)
    transcript["segments"][-1]["text"] = "Updated after signing."
    notes.write_json(path, transcript)
    for query in ("", "?provider=llama", "?provider=openai"):
        assert client.get(base + query).json()["draft"] == final
        assert client.post(base + query, json={}).status_code == 409
        assert client.put(base + query, json={**latest, "changes": {}}).status_code == 409
        assert client.post(base + "/sign" + query, json={**latest, "signer": "Second reviewer"}).status_code == 409
    assert client.post(url("/corrections"), json={**new, **latest}).status_code == 409


def test_local_input_as_separate_source_and_discard_an_edit(recorder, monkeypatch):
    client, base, visit, version = recorder
    url = lambda action="": base + action + "?provider=llama"
    fact = "I measured a pulse of 72 beats per minute."
    calls = []

    def suggest(turns, *, narrative, instructions, review):
        assert narrative
        calls.append((turns, review))
        return [NarrativeItem(section="examination", text="Pulse was 72 beats per minute." if len(calls) == 1 else "Pulse measured at 72 beats per minute.",
                              sources=[next(i for i, speaker, words in turns if speaker == "clinician clarification" and words == fact)])]

    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(suggest=suggest))
    payload = {**version, "section": "examination", "instruction": "Include the pulse I measured.", "clarification": fact}
    assert client.post(url("/corrections"), json={**payload, "target_id": "entry-1"}).status_code == 409
    proposed = client.post(url("/corrections"), json=payload).json()["draft"]
    candidate = proposed["proposal"]["point"]
    assert candidate["source_ids"] == [] and candidate["evidence"] == [] and candidate["clarifications"] == [fact]
    assert calls[0][1]["current_entry"] == "" and notes.read_json(visit/"transcript.json")["segments"][-1]["speaker"] == "patient"
    draft = client.post(url("/corrections/decision"), json={**version, "revision": proposed["revision"],
                        "decision": "accept", "proposal_id": proposed["proposal"]["id"]}).json()["draft"]
    change = {**payload, "revision": draft["revision"], "target_id": candidate["id"], "clarification": "",
              "instruction": "Reword the pulse observation."}
    second = client.post(url("/corrections"), json=change).json()["draft"]
    assert calls[1][1]["current_entry"] == candidate["text"]
    assert any(role == "clinician clarification" and text == fact for _, role, text in calls[1][0])
    assert second["proposal"]["point"]["id"] == candidate["id"]
    discarded = client.post(url("/corrections/decision"), json={**version, "revision": second["revision"],
                           "proposal_id": second["proposal"]["id"], "decision": "discard"}).json()["draft"]
    assert discarded["items"] == draft["items"] and "proposal" not in discarded
    updated = client.post(url("/corrections"), json={**change, "revision": discarded["revision"]}).json()["draft"]
    accepted = client.post(url("/corrections/decision"), json={**version, "revision": updated["revision"],
                          "proposal_id": updated["proposal"]["id"], "decision": "accept"}).json()["draft"]
    assert accepted["items"][0] == draft["items"][0] and accepted["items"][1] == updated["proposal"]["point"]


def test_unsupported_failed_and_stale_corrections_preserve_the_draft(recorder, monkeypatch):
    client, base, visit, version = recorder
    url = lambda action="": base + action + "?provider=openai"
    original = notes.note_file(visit, "openai").read_bytes()
    payload = {**version, "section": "examination", "instruction": "Add the fingertip check."}
    monkeypatch.setattr(cloud_notes, "suggest", lambda *a, **k: [NarrativeItem(section="examination", text="Normal objective sensation.", sources=[1, 2, 3])])
    assert client.post(url("/corrections"), json=payload).status_code == 422
    assert client.post(url("/corrections"), json={**payload, "instruction": " "}).status_code == 422

    def fail(*args, **kwargs):
        raise ModelUnavailable("Model offline")

    monkeypatch.setattr(cloud_notes, "suggest", fail)
    assert client.post(url("/corrections"), json=payload).status_code == 503
    assert notes.note_file(visit, "openai").read_bytes() == original
    payload["section"] = "history"
    path = visit / "transcript.json"
    def mutate(*args, **kwargs):
        transcript = notes.read_json(path)
        transcript["segments"][0]["text"] = "An updated history."
        notes.write_json(path, transcript)
        return [NarrativeItem(section="history", text="When asked to imagine touching the fingertips, the patient said they felt the same.", sources=[1, 2, 3])]
    monkeypatch.setattr(cloud_notes, "suggest", mutate)
    assert client.post(url("/corrections"), json=payload).status_code == 409
    assert notes.note_file(visit, "openai").read_bytes() == original


def test_legacy_note_and_concurrent_signing_share_one_final_version(recorder, monkeypatch):
    client, base, _, version = recorder
    def suggest(turns, *, narrative, instructions, review):
        assert review["section"] == "history"
        return [NarrativeItem(section="history", text="Finger tingling occurs after typing.", sources=[1])]
    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(suggest=suggest))
    reply = client.post(base + "/corrections", json={**version, "section": "reported", "target_id": "entry-1",
                        "instruction": "Mention the fingers."})
    reply.raise_for_status()
    draft = reply.json()["draft"]
    assert draft["proposal"]["point"]["section"] == "reported"
    accepted = client.post(base + "/corrections/decision", json={**version, "revision": draft["revision"],
                           "proposal_id": draft["proposal"]["id"], "decision": "accept"}).json()["draft"]
    options = [("", accepted["revision"]), ("?provider=openai", 1)]
    def sign(option):
        query, revision = option
        return client.post(base + "/sign" + query, json={**version, "revision": revision, "signer": "Test reviewer"}).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(sign, options)) == [200, 409]
    assert client.get(base).json()["draft"] == client.get(base + "?provider=llama").json()["draft"]


def test_changed_transcript_allows_discard_but_prevents_acceptance(recorder, monkeypatch):
    client, base, visit, version = recorder
    url = lambda action="": base + action + "?provider=openai"
    monkeypatch.setattr(cloud_notes, "suggest", lambda *a, **k: [
        NarrativeItem(section="reason", text="The fingers tingle after typing.", sources=[1])])
    proposal = client.post(url("/corrections"), json={**version, "section": "reason", "target_id": "entry-1",
                           "instruction": "Mention the fingers."}).json()["draft"]
    path = visit / "transcript.json"
    transcript = notes.read_json(path)
    transcript["segments"][0]["speaker"] = "doctor"
    notes.write_json(path, transcript)
    current = client.get(url()).json()
    choice = {"revision": proposal["revision"], "transcript_version": current["transcript_version"],
              "proposal_id": proposal["proposal"]["id"]}
    assert client.post(url("/corrections/decision"), json={**choice, "decision": "accept"}).status_code == 409
    result = client.post(url("/corrections/decision"), json={**choice, "decision": "discard"})
    result.raise_for_status()
    draft = result.json()["draft"]
    assert draft["stale"] and "proposal" not in draft and draft["items"][0]["text"] == "Tingling after typing."


def test_several_questions_and_one_yes_do_not_support_a_new_symptom():
    from clinical_assistant import review
    rows = [("doctor", "Does it wake you up?"), ("doctor", "Does shaking your hand help?"), ("patient", "Yes.")]
    turns = [{"id": str(i), "speaker": who, "text": words} for i, (who, words) in enumerate(rows, 1)]
    item = NarrativeItem(section="history", text="Shaking the hand helps.", sources=[3])
    with pytest.raises(notes.InvalidDraft, match="which question"):
        review.correction_point(item, turns, turns, "history", "history", None, "")
