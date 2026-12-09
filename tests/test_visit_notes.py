import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, notes
from clinical_assistant.note_model import InvalidDraft, LocalNoteModel, ModelUnavailable, Suggestion


def point(section, text, *sources):
    return Suggestion(section=section, text=text, sources=list(sources))


def fixture_model(suggest, classify=lambda context, turn: None):
    return SimpleNamespace(name="test model", suggest=suggest, classify=classify)


@pytest.fixture
def visit(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    visit_id = str(uuid4())
    directory = tmp_path / visit_id
    directory.mkdir()
    rows = [("doctor", "Does either knee hurt?"), ("patient", "My knee aches for two weeks. No fever."),
            ("doctor", "I see a bruise."), ("doctor", "I will call you on Monday."), ("unknown", "Unclear words.")]
    doc = {"visit_id": visit_id, "segments": [
        {"id": f"seg-{i}", "speaker": role, "start": i * 2, "end": i * 2 + 1.5, "text": words}
        for i, (role, words) in enumerate(rows, 1)
    ]}
    notes.write_json(directory / "transcript.json", doc)
    calls = []

    def suggest(turns):
        calls.append(turns)
        return [point("reported", "Knee aches for two weeks.", 2), point("findings", "The doctor sees a bruise.", 3),
                point("plan", "The doctor will call on Monday.", 4)]

    monkeypatch.setattr(notes, "local_model", lambda: fixture_model(suggest))
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        yield client, f"/api/visits/{visit_id}/draft-note", directory, calls


def test_generate_review_save_and_reopen(visit):
    client, url, directory, calls = visit
    assert client.get(url).json()["draft"] is None
    response = client.post(url)
    response.raise_for_status()
    result = response.json()
    assert result["unassigned"] == 1
    assert len(calls) == 1 and len(calls[0]) == 4
    draft = result["draft"]
    assert draft["status"] == "draft" and draft["revision"] == 1
    symptom = draft["items"][0]
    assert symptom["warnings"] == [] and symptom["evidence"][0]["id"] == "seg-2"
    assert symptom["evidence"][0]["start"] == 4 and symptom["evidence"][0]["end"] == 5.5
    changes = {symptom["id"]: "Knee aches for 2 weeks.", draft["items"][2]["id"]: ""}
    payload = {"changes": changes, "revision": 1, "transcript_version": result["transcript_version"]}
    updated = client.put(url, json=payload).json()["draft"]
    assert updated["revision"] == 2 and updated["edited"] and len(updated["items"]) == 2
    assert updated["items"][0]["text"] == changes[symptom["id"]]
    assert updated["items"][0]["source_ids"] == ["seg-2"] and not updated["items"][0]["warnings"]
    assert client.put(url, json=payload).status_code == 409
    assert client.get(url).json()["draft"] == client.post(url).json()["draft"] == updated
    assert len(calls) == 1
    assert (directory / "draft-note.json").stat().st_mode & 0o077 == 0


def test_changed_speaker_labels_preserve_edited_draft(visit):
    client, url, directory, calls = visit
    result = client.post(url).json()
    payload = {"changes": {}, "revision": 1, "transcript_version": result["transcript_version"]}
    client.put(url, json=payload).raise_for_status()
    path = directory / "transcript.json"
    doc = json.loads(path.read_text())
    doc["segments"][1]["speaker"] = "doctor"
    notes.write_json(path, doc)
    draft = client.post(url).json()["draft"]
    assert draft["stale"] and draft["edited"] and len(calls) == 1
    assert draft["items"][0]["warnings"] and draft["items"][0]["evidence"][0]["speaker"] == "doctor"
    assert client.put(url, json={**payload, "revision": 2}).status_code == 409


def test_evidence_checks_and_patient_versus_observed(visit, monkeypatch):
    client, url, _, _ = visit
    suggestions = [point("reported", "Left knee aches for four days.", 2),
                   point("reported", "The patient has fever.", 2),
                   point("findings", "The knee aches.", 1, 2),
                   point("plan", "Perform surgery.", 1)]
    monkeypatch.setattr(notes, "local_model", lambda: fixture_model(lambda _: suggestions))
    items = client.post(url).json()["draft"]["items"]
    assert [i["section"] for i in items] == ["reported", "reported"]
    flagged = next(item for item in items if item["warnings"])
    assert all(term not in flagged["text"].lower() for term in ["left", "four"])
    assert len(flagged["warnings"]) == 3
    assert "No fever" in flagged["text"] and any("denied" in w for w in flagged["warnings"])
    assert notes.evidence_warnings("Knee aches.", "reported", flagged["evidence"]) == []


def test_repeated_generation_and_failures(visit, monkeypatch):
    client, url, directory, _ = visit
    def fail():
        raise ModelUnavailable("Model offline")
    monkeypatch.setattr(notes, "local_model", fail)
    assert client.post(url).status_code == 503
    assert not (directory / "draft-note.json").exists()
    calls = []

    def invalid(turns):
        return [point("reported", "Unsupported.", 999)]
    monkeypatch.setattr(notes, "local_model", lambda: fixture_model(invalid))
    assert client.post(url).status_code == 422 and not (directory / "draft-note.json").exists()

    def valid(turns):
        calls.append(1)
        return [point("reported", "Knee aches.", 2)]
    monkeypatch.setattr(notes, "local_model", lambda: fixture_model(valid))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: notes.generate_note(directory), range(2)))
    assert results[0] == results[1] and calls == [1]


def test_draft_rejects_an_invalid_model_citation():
    model = object.__new__(LocalNoteModel)
    model.batches = lambda turns: [turns]
    model.prompt = lambda *args: []
    model.complete = lambda prompt: '{"items":[{"section":"reported","text":"Knee pain.","sources":[17]}]}'
    with pytest.raises(InvalidDraft):
        model.suggest([(1, "patient", "My knee hurts.")])


def test_llm_recovers_an_omitted_patient_reply_with_its_question():
    turns = {1: {"id": "p1", "speaker": "patient", "text": "My knee hurts."},
             2: {"id": "d2", "speaker": "doctor", "text": "Any swelling?"},
             3: {"id": "p3", "speaker": "patient", "text": "A little."}}
    called = []
    def classify(context, target):
        called.append((context, target))
        return "reported"
    initial = notes.supported_points([point("reported", "Knee pain.", 1)], turns)
    items = notes.cover_uncited_turns(fixture_model(None, classify), initial, turns)
    assert len(called) == 1 and called[0][0][-1][2] == "Any swelling?"
    assert [p["source_ids"] for p in items] == [["p1"], ["d2", "p3"]]
    assert "A little." in items[1]["text"]


def test_part_of_a_cited_turn_can_still_be_missing():
    turns = {1: {"id": "p1", "speaker": "patient", "text": "My knee hurts. Walking makes it worse."}}
    initial = notes.supported_points([point("reported", "Knee pain.", 1)], turns)
    model = fixture_model(None, lambda context, turn: "reported" if turn[2] == "Walking makes it worse." else None)
    items = notes.cover_uncited_turns(model, initial, turns)
    assert len(items) == 2 and "Walking makes it worse." in items[1]["text"]


def test_speaker_change_during_inference_does_not_save_outdated_note(visit, monkeypatch):
    client, url, directory, _ = visit
    def relabel(turns):
        path = directory / "transcript.json"
        doc = json.loads(path.read_text())
        doc["segments"][1]["speaker"] = "doctor"
        notes.write_json(path, doc)
        return []
    monkeypatch.setattr(notes, "local_model", lambda: fixture_model(relabel))
    assert client.post(url).status_code == 409 and not (directory / "draft-note.json").exists()


def test_patient_question_does_not_erase_the_report_before_it():
    turns = {1: {"id": "p1", "speaker": "patient", "text": "My knee hurts. Can I keep walking?"},
             2: {"id": "d2", "speaker": "doctor", "text": "Of course. Is it the right knee?"}}
    items = notes.supported_points([point("reported", "Knee pain.", 1), point("findings", "Right knee pain.", 2)], turns)
    assert [(i["section"], i["text"]) for i in items] == [("reported", "Knee pain.")]


def test_unanswered_followup_does_not_become_a_citation_for_an_earlier_fact():
    turns = {1: {"id": "p1", "speaker": "patient", "text": "My knee hurts."},
             2: {"id": "d2", "speaker": "doctor", "text": "What makes it worse?"}}
    items = notes.supported_points([point("reported", "Knee pain.", 1, 2)], turns)
    assert items[0]["source_ids"] == ["p1"]


def test_short_answer_has_both_sources():
    turns = {1: {"id": "d1", "speaker": "doctor", "text": "Any swelling?"},
             2: {"id": "p2", "speaker": "patient", "text": "No."}}
    items = notes.supported_points([point("reported", "No swelling.", 2)], turns)
    assert items[0]["source_ids"] == ["d1", "p2"]


def test_decimal_measurement_is_checked_as_a_whole():
    source = [{"speaker": "doctor", "text": "Temperature is 37.5 degrees. Any pain?"}]
    assert notes.evidence_warnings("Temperature 37.5 degrees.", "findings", source) == []
    assert any("number" in w for w in notes.evidence_warnings("Temperature 38.5 degrees.", "findings", source))


def test_model_selection_keeps_three_drafts_and_edits_separate(visit, monkeypatch):
    from clinical_assistant import cloud_notes
    from clinical_assistant.note_model import NarrativeItem

    client, url, directory, _ = visit
    original = client.post(url).json()["draft"]
    llama_url, openai_url = url + "?provider=llama", url + "?provider=openai"
    assert client.get(llama_url).json()["draft"] is None
    assert client.get(openai_url).json()["earlier_draft_available"]
    calls = []

    def local(turns, *, narrative, instructions):
        assert narrative
        calls.append(("llama", turns))
        return [NarrativeItem(section="reason", text="Knee pain.", sources=[2])]

    def cloud(turns, key, *, instructions):
        assert key == "test-key"
        calls.append(("openai", turns))
        return [NarrativeItem(section="history", text="Knee aches for two weeks.", sources=[2]),
                NarrativeItem(section="examination", text="I see a bruise.", sources=[3])]

    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(name="local weights", suggest=local))
    monkeypatch.setattr(cloud_notes, "suggest", cloud)
    a = client.post(llama_url, json={}).json()
    b = client.post(openai_url, json={"api_key": "test-key"}).json()
    assert a["draft"]["provider"] == "llama" and b["draft"]["provider"] == "openai"
    assert a["draft"]["model"] == "local weights" and b["draft"]["model"] == cloud_notes.MODEL
    assert calls[0][1] == calls[1][1] and len(calls[1][1]) == 4
    assert a["draft"]["source_version"] == b["draft"]["source_version"]
    assert b["draft"]["items"][1]["evidence"][0]["id"] == "seg-3"
    change = {"changes": {b["draft"]["items"][0]["id"]: "Edited cloud history."},
              "revision": 1, "transcript_version": b["transcript_version"]}
    assert client.put(llama_url, json=change).status_code == 409
    updated = client.put(openai_url, json=change).json()["draft"]
    assert client.post(openai_url, json={}).json()["draft"] == updated and updated["edited"]
    assert client.get(llama_url).json()["draft"] == a["draft"]
    assert client.get(url).json()["draft"] == original and len(calls) == 2
    for path in directory.glob("draft-note*.json"):
        assert "test-key" not in path.read_text()


def test_questions_and_patient_reports_cannot_fill_clinician_sections():
    from clinical_assistant.note_model import NarrativeItem

    rows = [("doctor", "Right. So did you get an MRI?"), ("patient", "There is a little swelling."),
            ("doctor", "Yeah."), ("doctor", "My impression is a mild sprain."),
            ("doctor", "If the swelling persists, I will arrange an X-ray.")]
    turns = {i: {"id": str(i), "speaker": role, "text": text} for i, (role, text) in enumerate(rows, 1)}
    suggestions = [NarrativeItem(section="examination", text="The doctor observed swelling.", sources=[2, 3]),
                   NarrativeItem(section="plan", text="An MRI was ordered.", sources=[1]),
                   NarrativeItem(section="assessment", text=rows[3][1], sources=[4]),
                   NarrativeItem(section="plan", text="I will arrange an X-ray.", sources=[5]),
                   NarrativeItem(section="plan", text=rows[4][1], sources=[5])]
    points, review = notes.narrative_points(suggestions, turns)
    assert [(p["section"], p["text"]) for p in points] == [("assessment", rows[3][1]), ("plan", rows[4][1])]
    assert review == ["plan"]
    assert notes.narrative_points(suggestions[:2], turns) == ([], [])


def test_cloud_failure_does_not_fall_back_to_llama_or_replace_an_old_draft(visit, monkeypatch):
    from clinical_assistant import cloud_notes

    client, url, directory, local_calls = visit
    original = client.post(url).json()["draft"]
    cloud_url = url + "?provider=openai"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client.post(cloud_url, json={}).status_code == 503
    assert client.post(cloud_url, json={}, headers={"Origin": "https://other.invalid"}).status_code == 403
    assert client.post(cloud_url).status_code == 415
    monkeypatch.setattr(cloud_notes, "suggest", lambda *args, **kwargs: [SimpleNamespace(sources=[1000])])
    assert client.post(cloud_url, json={}).status_code == 422
    assert client.get(cloud_url).json()["draft"] is None
    assert not (directory / "draft-note-openai.json").exists()
    assert client.get(url).json()["draft"] == original and len(local_calls) == 1


def test_responses_request_uses_only_attributed_text_and_validates_completion(monkeypatch):
    from clinical_assistant import cloud_notes

    turns = [(1, "patient", "My knee hurts.")]
    items = {"items": [{"section": "reason", "text": "Knee pain.", "sources": [1]}]}
    response = {"status": "completed", "output": [{"type": "message",
                "content": [{"type": "output_text", "text": json.dumps(items)}]}]}
    request = {}

    def respond(req):
        assert (req.get_method(), req.full_url) == ("POST", "https://api.openai.com/v1/responses")
        assert req.get_header("Authorization") == "Bearer test-key"
        request.update(json.loads(req.data))
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(cloud_notes, "open_api_request", respond)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert cloud_notes.suggest(turns)[0].text == "Knee pain."
    assert request["model"] == "gpt-6.2-sol" and request["store"] is False
    assert request["input"] == 'Numbered dialogue\n1 patient: "My knee hurts."'
    assert request["text"]["format"]["strict"] and "tools" not in request
    response["status"] = "incomplete"
    with pytest.raises(InvalidDraft):
        cloud_notes.suggest(turns)


def test_openai_uses_the_configured_https_proxy(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    from clinical_assistant import cloud_notes

    tunnels = []

    class Proxy(BaseHTTPRequestHandler):
        def do_CONNECT(self):
            tunnels.append((self.path, self.headers.get("Authorization")))
            self.send_response(403)
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Proxy) as server:
        monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
        server.timeout = 3
        worker = Thread(target=server.handle_request, daemon=True)
        worker.start()
        try:
            with pytest.raises(ModelUnavailable, match="configured proxy"):
                cloud_notes.suggest([(1, "patient", "Fictional visit.")], "fictional-key")
        finally:
            worker.join(timeout=5)
    assert tunnels == [("api.openai.com:443", None)]


def test_openai_reports_dns_certificate_timeout_and_authentication_errors(monkeypatch):
    from socket import gaierror
    from ssl import SSLCertVerificationError
    from urllib.error import HTTPError, URLError
    from clinical_assistant import cloud_notes

    cases = [(URLError(gaierror("unreachable")), "resolve"),
             (URLError(SSLCertVerificationError("untrusted")), "TLS certificate"),
             (TimeoutError(), "timed out"),
             (HTTPError(cloud_notes.RESPONSES_URL, 401, "Unauthorized", {}, BytesIO()), "rejected the API key")]
    for error, message in cases:
        def fail(req):
            raise error
        monkeypatch.setattr(cloud_notes, "open_api_request", fail)
        with pytest.raises(ModelUnavailable, match=message):
            cloud_notes.suggest([], "fictional-key")


def test_two_minute_history_does_not_promote_question_options_to_facts():
    from clinical_assistant.note_model import NarrativeItem

    rows = [("doctor", "Did your knee feel unstable or give out?"), ("patient", "I heard a pop."),
            ("doctor", "Can you bear full weight or bend it?"), ("patient", "I can walk."),
            ("patient", "My left knee hurts."), ("doctor", "I'll keep that in mind.")]
    turns = {i: {"id": str(i), "speaker": role, "text": text} for i, (role, text) in enumerate(rows, 1)}
    dialogue = [(i, s["speaker"], s["text"]) for i, s in turns.items()]
    assert [row[0] for row in notes.history_dialogue(dialogue)] == [2, 4, 5]
    assert not list(notes.doctor_statements(rows[-1][1]))
    proposed = NarrativeItem(section="history", text="The patient reports left knee pain. The knee felt unstable.",
                             sources=[1, 2, 3])
    points, review = notes.narrative_points([proposed], turns)
    assert [(p["text"], p["source_ids"]) for p in points] == [("The patient reports left knee pain.", ["5"])]
    assert review == ["history"]


def test_openai_update_recovers_patient_reports_and_keeps_citations(visit, monkeypatch):
    from clinical_assistant.note_model import NarrativeItem

    client, url, directory, _ = visit
    url += "?provider=openai"
    rows = [("patient", "My neck has hurt for two weeks. I feel it in my hands."),
            ("patient", "When I'm typing, my fingers tingle."),
            ("doctor", "Does it wake you up?"), ("doctor", "Does shaking your hands help?"),
            ("patient", "Yes."), ("patient", "My hands get numb at night."),
            ("doctor", "I would check your arm strength.")]
    doc = notes.read_json(directory / "transcript.json")
    doc["segments"] = [{"id": f"seg-{i}", "speaker": role, "start": i, "end": i + 0.9, "text": words}
                       for i, (role, words) in enumerate(rows, 1)]
    notes.write_json(directory / "transcript.json", doc)
    _, digest = notes.transcript_snapshot(directory)
    path = directory / "draft-note-openai.json"
    old_draft = {"status": "draft", "provider": "openai", "model": notes.cloud_notes.MODEL,
                 "revision": 1, "format_version": 2, "edited": False, "items": [],
                 "source_version": digest, "review_sections": ["reason", "history"]}
    notes.write_json(path, old_draft)
    assert client.get(url).json()["draft"]["stale"]
    calls = []

    def suggest(turns, api_key, *, instructions):
        calls.append(turns)
        return [NarrativeItem(section="reason", text="Two weeks of neck pain extending to the hands.", sources=[1]),
                NarrativeItem(section="history", text="The fingers tingle when typing. The patient reports numbness in the hands at night.",
                              sources=[2, 6]),
                NarrativeItem(section="history", text="Shaking the hands relieves the numbness.", sources=[3, 4, 5, 6]),
                NarrativeItem(section="plan", text=rows[-1][1], sources=[7])]

    monkeypatch.setattr(notes.cloud_notes, "suggest", suggest)
    response = client.post(url, json={})
    response.raise_for_status()
    draft = response.json()["draft"]
    assert not draft["stale"] and draft["format_version"] == notes.NARRATIVE_VERSION and draft["revision"] == 2
    assert [(p["section"], p["source_ids"]) for p in draft["items"]] == [
        ("reason", ["seg-1"]), ("history", ["seg-2", "seg-6"]), ("plan", ["seg-7"])]
    assert draft["items"][1]["evidence"][0]["start"] == 2
    assert draft["review_sections"] == ["history"]
    assert [s["id"] for s in draft["review_evidence"]["history"]] == ["seg-6"]
    assert client.get(url).json()["draft"] == client.post(url, json={}).json()["draft"] == draft
    assert len(calls) == 1
    notes.write_json(path, {**old_draft, "edited": True})
    assert client.post(url, json={}).json()["draft"]["edited"]
    assert notes.read_json(path)["revision"] == 1 and len(calls) == 1


def test_patient_question_words_and_a_doctors_answer_cannot_confirm_an_injury():
    rows = [("patient", "My neck hurts. When will the bruising stop?"),
            ("doctor", "Was there an injury?"), ("doctor", "No.")]
    turns = {i: {"id": str(i), "speaker": role, "text": words} for i, (role, words) in enumerate(rows, 1)}
    assert notes.declarations(rows[0][1]) == ["My neck hurts."]
    assert notes.check_history("There is bruising on the neck.", [turns[1]], turns) == ("", [], True)
    assert notes.check_history("No recent neck injury.", list(turns.values()), turns) == ("", [], True)


def test_local_narrative_accepts_singular_citation_without_repeating_inference():
    from clinical_assistant.note_model import NarrativeItem

    model = object.__new__(LocalNoteModel)
    model.batches = lambda turns, *args, **kwargs: [turns]
    model.prompt = lambda *args, **kwargs: []
    calls = []
    def complete(prompt):
        calls.append(prompt)
        return '{"items":[{"section":"history","text":"Knee pain.","source":1},{"section":"plan","text":"Not documented.","sources":[]}]}'
    model.complete = complete
    result = model.suggest([(1, "patient", "My knee hurts.")], narrative=True)
    assert result == [NarrativeItem(section="history", text="Knee pain.", sources=[1])] and len(calls) == 1
