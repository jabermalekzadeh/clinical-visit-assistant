import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, cloud_notes, confirmation, conversation, notes, speech
from clinical_assistant.note_model import ModelUnavailable, ReviewChange, ReviewTurn


@pytest.fixture
def visit(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    root = tmp_path / str(uuid4())
    root.mkdir()
    rows = [("patient", "My neck hurts after typing."), ("doctor", "Imagine touching each fingertip."),
            ("patient", "All my fingertips feel the same."), ("doctor", "I will call you on Monday.")]
    notes.write_json(root / "transcript.json", {"visit_id": root.name, "segments": [
        {"id": f"s{i}", "speaker": role, "text": text, "start": i, "end": i + .8}
        for i, (role, text) in enumerate(rows, 1)]})
    _, digest = notes.transcript_snapshot(root)
    base = f"/api/visits/{root.name}/draft-note"
    for provider in ("llama", "openai", None):
        notes.write_json(notes.note_file(root, provider), {
            "status": "draft", "revision": 1, "provider": provider, "model": provider or "local",
            "source_version": digest, "format_version": notes.NARRATIVE_VERSION, "edited": False,
            "items": [{"id": "p1", "section": "reason" if provider else "reported", "text": "Neck pain.", "source_ids": ["s1"]}]})
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        yield client, base, root, {"revision": 1, "transcript_version": digest}


def edit(section, text, refs, entry=0, fact=""):
    return ReviewChange(section=section, text=text, sources=refs, entry=entry, fact=fact)


def turn(*changes, reply=""):
    return ReviewTurn(changes=list(changes), reply=reply)


def message(version, words):
    return {**version, "message_id": str(uuid4()), "message": words}


def test_spoken_review_across_sections_followup_and_undo(visit, monkeypatch):
    client, base, root, ver = visit
    def url(action=""):
        return base + action + "?provider=llama"
    reason = edit("reason", "Neck pain after typing.", [1], 1)
    plan = edit("plan", "The clinician will call on Monday.", [4])
    revised_plan = edit("plan", "Monday phone call.", [4], 2)
    responses = iter([turn(reason, plan), turn(reply="Which day should the plan mention?"), turn(revised_plan)])
    contexts = []
    def model(turns, context):
        contexts.append(context)
        return next(responses)
    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(review_turn=model))
    original = client.get(url()).json()["draft"]["items"]
    first = message(ver, "Mention typing in the reason and the Monday call in the plan.")
    result = client.post(url("/feedback"), json=first).json()["draft"]
    assert [p["text"] for p in result["items"]] == [reason.text, plan.text]
    assert len(result["conversation"][0]["changes"]) == 2 and result["can_undo"]
    assert client.post(url("/feedback"), json=first).json()["draft"] == result
    assert client.post(url("/feedback"), json={**first, "message": "A different message."}).status_code == 409
    assert client.post(url("/feedback"), json=message(ver, "Stale edit.")).status_code == 409
    v2 = {**ver, "revision": 2}
    question = client.post(url("/feedback"), json=message(v2, "Check the plan.")).json()["draft"]
    assert question["items"] == result["items"] and not question["conversation"][-1]["changes"]
    assert [p["entry"] for p in contexts[-1]["entries"]] == [1, 2]
    after = client.post(url("/feedback"), json=message({**ver, "revision": 3}, "Use Monday and make that shorter.")).json()["draft"]
    assert contexts[-1]["last_changed_entries"] == [1, 2] and "Which day" in contexts[-1]["conversation"][-1]["assistant"]
    assert after["items"][0] == result["items"][0] and after["items"][1]["text"] == revised_plan.text
    assert after["items"][1]["id"] == result["items"][1]["id"]
    undo1 = client.post(url("/undo"), json={**ver, "revision": 4}).json()["draft"]
    assert undo1["items"] == result["items"] and undo1["conversation"][-1]["changes"][0]["after"]["text"] == plan.text
    undo2 = client.post(url("/undo"), json={**ver, "revision": 5}).json()["draft"]
    assert undo2["items"] == original and not undo2["can_undo"]
    assert client.get(url()).json()["draft"] == undo2
    assert client.post(url("/undo"), json={**ver, "revision": 6}).status_code == 409
    assert not (root / "signed-note.json").exists()


def test_explicit_new_facts_cloud_schema_and_sign_exact_visible_note(visit, monkeypatch):
    client, base, root, ver = visit
    fact = "I measured a pulse of 72 beats per minute."
    sent = []
    def respond(req):
        assert (req.get_method(), req.full_url) == ("POST", "https://api.openai.com/v1/responses")
        assert req.get_header("Authorization") == "Bearer fictional-review-key"
        payload = json.loads(req.data)
        assert payload["store"] is False
        assert payload["text"]["format"]["strict"] and payload["text"]["format"]["name"] == "note_review"
        assert "entries" in payload["input"] and fact in payload["input"]
        assert root.name not in payload["input"] and "fictional-review-key" not in str(payload)
        sent.append(payload)
        value = turn(edit("examination", "Pulse measured at 72 beats per minute.", [], fact=fact))
        result = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": value.model_dump_json()}]}]}
        return BytesIO(json.dumps(result).encode())
    monkeypatch.setattr(cloud_notes, "open_api_request", respond)
    url = base + "/feedback?provider=openai"
    body = {**message(ver, fact), "api_key": "fictional-review-key"}
    assert client.post(url, json=body, headers={"Origin": "https://example.invalid"}).status_code == 403
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: client.post(url, json=body).json()["draft"], range(2)))
    assert results[0] == results[1] and len(sent) == 1
    point = results[0]["items"][1]
    assert point["clarifications"] == [fact] and not point["evidence"]
    assert "fictional-review-key" not in notes.note_file(root, "openai").read_text()
    ver["revision"] = results[0]["revision"]
    signed = client.post(base + "/sign?provider=openai", json={**ver, "signer": "Fictional Reviewer"}).json()["draft"]
    assert signed["status"] == "signed" and signed["items"] == results[0]["items"] and "conversation" not in signed
    for provider in ("llama", "openai"):
        suffix = "?provider=" + provider
        assert client.get(base + suffix).json()["draft"] == signed
        assert client.post(base + "/feedback" + suffix, json=message(ver, "Change it.")).status_code == 409
        assert client.post(base + "/undo" + suffix, json=ver).status_code == 409
        assert client.post(base + "/dictation" + suffix, content=b"audio", headers={"Content-Type": "audio/wav"}).status_code == 409


@pytest.mark.parametrize("change,words", [
    (edit("assessment", "Cervical radiculopathy.", [4]), "Recheck the assessment."),
    (edit("examination", "Normal fingertip sensation.", [2, 3]), "Was the examination performed?"),
    (edit("examination", "Left arm is weak.", [], fact="Left arm is weak"), "Check whether the left arm is weak."),
    (edit("history", "Neck pain and numb fingertips.", [1]), "Recheck the patient's history."),
    (edit("reason", "", [], 1), "What is the main complaint?"),
])
def test_unverified_batch_asks_without_partial_edits(visit, monkeypatch, change, words):
    client, base, _, ver = visit
    monkeypatch.setattr(cloud_notes, "review_turn", lambda *args: turn(edit("plan", "Call on Monday.", [4]), change))
    old = client.get(base + "?provider=openai").json()["draft"]
    result = client.post(base + "/feedback?provider=openai", json=message(ver, words)).json()["draft"]
    assert result["items"] == old["items"] and not result["can_undo"]
    assert result["conversation"][-1]["reply"].endswith("?") and not result["conversation"][-1]["changes"]


def test_removal_move_undo_order_and_manual_edit(visit, monkeypatch):
    client, base, root, ver = visit
    url = lambda action="": base + action + "?provider=llama"
    file = notes.note_file(root, "llama")
    note = notes.read_json(file)
    note["items"].append({"id": "p2", "section": "history", "text": "I will call you on Monday.", "source_ids": ["s4"]})
    notes.write_json(file, note)
    changes = turn(edit("plan", "I will call you on Monday.", [4], 2), edit("reason", "", [], 1))
    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(review_turn=lambda *a: changes))
    before = client.get(url()).json()["draft"]["items"]
    changed = client.post(url("/feedback"), json=message(ver, "Move the phone call to the plan and remove the reason.")).json()["draft"]
    assert len(changed["items"]) == 1 and changed["items"][0]["id"] == "p2" and changed["items"][0]["section"] == "plan"
    restored = client.post(url("/undo"), json={**ver, "revision": 2}).json()["draft"]
    assert restored["items"] == before
    edited = client.post(url("/feedback"), json=message({**ver, "revision": 3}, "Move the call and remove the reason.")).json()["draft"]
    response = client.put(url(), json={**ver, "revision": edited["revision"], "changes": {"p2": "Phone call on Monday."}})
    assert response.status_code == 200 and not response.json()["draft"]["can_undo"]
    assert client.post(url("/undo"), json={**ver, "revision": 5}).status_code == 409


def test_feedback_failure_changed_transcript_and_pending_proposal(visit, monkeypatch):
    client, base, root, ver = visit
    path = notes.note_file(root, "openai")
    body = message(ver, "Review the plan.")
    url = base + "/feedback?provider=openai"
    original = path.read_bytes()
    def fail(*args):
        raise ModelUnavailable("Model offline")
    monkeypatch.setattr(cloud_notes, "review_turn", fail)
    assert client.post(url, json=body).status_code == 503
    assert path.read_bytes() == original
    note = notes.read_json(path)
    note["proposal"] = {"id": "previous", "target_id": None, "instruction": "Older request", "point": note["items"][0]}
    notes.write_json(path, note)
    assert client.post(url, json=body).status_code == 409
    path.write_bytes(original)
    def relabel(*args):
        doc = notes.read_json(root / "transcript.json")
        doc["segments"][0]["speaker"] = "doctor"
        notes.write_json(root / "transcript.json", doc)
        return turn(reply="Which part?")
    monkeypatch.setattr(cloud_notes, "review_turn", relabel)
    assert client.post(url, json=body).status_code == 409 and path.read_bytes() == original


def test_temporary_dictation_and_retry(visit, monkeypatch):
    client, base, root, _ = visit
    url = base + "/dictation?provider=llama"
    original = {p.name: p.read_bytes() for p in root.iterdir()}
    paths = []
    def transcribe(file):
        paths.append(file)
        assert file.read_bytes() == b"fictional microphone bytes"
        return "Add the follow-up call to the plan."
    monkeypatch.setattr(speech, "transcribe_feedback", transcribe)
    headers = {"Content-Type": "audio/webm;codecs=opus"}
    assert client.post(url, content=b"a", headers={**headers, "Origin": "https://example.invalid"}).status_code == 403
    assert client.post(url, content=b"a", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post(url, content=b"", headers=headers).status_code == 422
    assert client.post(url, content=b"fictional microphone bytes", headers=headers).json()["text"].startswith("Add the")
    assert len(paths) == 1 and not paths[0].exists()
    def silence(file):
        paths.append(file)
        raise ValueError("No speech was detected.")
    monkeypatch.setattr(speech, "transcribe_feedback", silence)
    assert client.post(url, content=b"silence", headers=headers).status_code == 422 and not paths[-1].exists()
    assert {p.name: p.read_bytes() for p in root.iterdir()} == original


def test_legacy_defaults_and_question_not_new_evidence(visit, monkeypatch):
    client, base, _, ver = visit
    monkeypatch.setattr(notes, "local_model", lambda: SimpleNamespace(review_turn=lambda *a: turn(
        edit("history", "When asked to imagine touching each fingertip, the patient said they all felt the same.", [2, 3]))))
    response = client.post(base + "/feedback", json=message(ver, "Include the imagined fingertip check."))
    assert response.json()["draft"]["items"][-1]["section"] == "reported"
    for phrase in ("Please check my assessment.", "Add the missing finding.", "Did I say the pulse was normal?"):
        with pytest.raises(notes.InvalidDraft):
            conversation.clinician_source(phrase, phrase)


def test_local_followup_on_one_entry_keeps_uncertainty_and_handles_ambiguous_focus():
    from clinical_assistant import local_review
    from clinical_assistant.note_model import NarrativeItem

    point = {"entry": 2, "section": "plan", "text": "The clinician will call the patient on Monday.", "sources": [1]}
    evidence = [(1, "doctor", "I will call you on Monday.")]
    fake = SimpleNamespace(suggest=lambda *args, **kwargs: [NarrativeItem(section="plan", text=point["text"], sources=[1])])
    change = local_review.write_change(fake, "Make that sentence shorter.", "plan", point, evidence, "")
    assert change.text == "Call the patient on Monday." and change.entry == 2 and change.sources == [1]

    entries = [dict(point, entry=1, section="history", text="Hand tingling."), point]
    ctx = {"entries": entries, "last_changed_entries": [1, 2], "conversation": [], "latest_message": "Make that sentence shorter."}
    clarification = local_review.review_turn(fake, evidence, ctx)
    assert not clarification.changes and clarification.reply.endswith("?")
    assert local_review.declared_fact("The grip was weak on the left.") == "The grip was weak on the left."
    assert local_review.declared_fact("Was the grip weak on the left?") == ""
    words = "Add that the grip was weak on the left and update the plan."
    assert conversation.clinician_source("the grip was weak on the left", words) == "the grip was weak on the left"


def test_whisper_only_uses_the_correction_audio(monkeypatch, tmp_path):
    import numpy as np
    fake_audio = np.full(16000, .2, dtype=np.float32)
    seen = []
    def transcribe(samples, **options):
        assert samples is fake_audio and options["condition_on_previous_text"] is False
        seen.append(options["language"])
        return {"segments": [{"text": " Please change the plan. ", "no_speech_prob": .12},
                             {"text": "hallucinated during silence", "no_speech_prob": .98}]}
    monkeypatch.setattr(speech, "speech_model", lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(speech, "decode_recording", lambda path, mode: (fake_audio, False))
    assert speech.transcribe_feedback(tmp_path / "feedback.wav") == "Please change the plan."
    monkeypatch.setattr(speech, "decode_recording", lambda path, mode: (np.zeros(16000), False))
    with pytest.raises(ValueError, match="No speech"):
        speech.transcribe_feedback(tmp_path / "silence.wav")
    assert seen == ["en"]


def test_confirm_exact_displayed_batch_and_sign_or_undo(visit, monkeypatch):
    client, base, root, ver = visit
    feedback = base + "/feedback?provider=openai"
    original = client.get(base + "?provider=openai").json()["draft"]["items"]
    transcript = (root / "transcript.json").read_bytes()
    reason = edit("reason", "Neck pain after typing.", [1], 1)
    exam = edit("examination", "The patient reported the same sensation at each fingertip on examination.", [2, 3])
    model_calls = []
    def propose(sources, context, key):
        model_calls.append(context["latest_message"])
        return turn(reason, exam)
    monkeypatch.setattr(cloud_notes, "review_turn", propose)
    request = "Mention typing in the reason and document that sensation felt the same on fingertip examination."
    for finish in ("undo", "sign"):
        proposal = client.post(feedback, json=message(ver, request)).json()["draft"]
        pending = proposal["pending_review"]
        assert proposal["items"] == original and pending["request"] == request
        assert client.get(base + "?provider=openai").json()["draft"]["pending_review"] == pending
        supported, disputed = pending["changes"]
        assert supported["before"]["id"] == "p1" and not supported["warning"]
        assert disputed["after"]["text"] == exam.text and "imagined" in disputed["warning"]
        assert [(s["speaker"], s["start"]) for s in disputed["context"]] == [("doctor", 2), ("patient", 3)]
        ver["revision"] = proposal["revision"]
        assert client.post(base + "/sign?provider=openai", json={**ver, "signer": "Test Reviewer"}).status_code == 409
        reply = message(ver, "Yes, I performed it. Add it.")
        assert client.post(feedback, json=reply).status_code == 409
        reply["confirmation_id"] = pending["id"]
        applied = client.post(feedback, json=reply).json()["draft"]
        assert client.post(feedback, json=reply).json()["draft"] == applied
        assert [p["text"] for p in applied["items"]] == [reason.text, exam.text]
        assert "pending_review" not in applied and applied["status"] == "draft"
        normal, confirmed = applied["items"]
        assert normal["source_ids"] == ["s1"] and "review_confirmation" not in normal
        assert not confirmed["source_ids"] and not confirmed["evidence"] and confirmed["clarifications"] == [exam.text]
        record = confirmed["review_confirmation"]
        assert record["text"] == exam.text and record["response"] == reply["message"]
        assert record["proposal_id"] == pending["id"] and record["context"] == disputed["context"]
        ver["revision"] = applied["revision"]
        if finish == "undo":
            restored = client.post(base + "/undo?provider=openai", json=ver).json()["draft"]
            assert restored["items"] == original
            ver["revision"] = restored["revision"]
        else:
            signed = client.post(base + "/sign?provider=openai", json={**ver, "signer": "Test Reviewer"}).json()["draft"]
            assert signed["items"] == applied["items"] and signed["status"] == "signed"
            assert client.get(base + "?provider=llama").json()["draft"] == signed
            assert client.post(feedback, json=reply).status_code == 409
    assert model_calls == [request, request] and (root / "transcript.json").read_bytes() == transcript


def test_revise_or_discard_displayed_proposal(visit, monkeypatch):
    client, base, _, ver = visit
    url = base + "/feedback?provider=openai"
    draft_url = base + "?provider=openai"
    exam = edit("examination", "The fingertips felt the same during examination.", [2, 3])
    left = edit("examination", "The left fingertips felt the same during examination.", [2, 3])
    history = edit("history", "When asked to imagine touching each fingertip, the patient noticed no difference.", [2, 3])
    calls = []
    responses = iter([turn(exam), ModelUnavailable("Model offline"), turn(left), turn(exam), turn(history)])
    def review_model(sources, context, key):
        calls.append(context)
        next_response = next(responses)
        if isinstance(next_response, Exception):
            raise next_response
        return next_response
    monkeypatch.setattr(cloud_notes, "review_turn", review_model)
    def send(words, pending_id=None):
        response = client.post(url, json={**message(ver, words), "confirmation_id": pending_id})
        if response.status_code == 200:
            ver["revision"] = response.json()["draft"]["revision"]
        return response
    original = client.get(draft_url).json()["draft"]["items"]
    words = "Document the fingertip examination and the patient's report of equal sensation."
    first = send(words).json()["draft"]["pending_review"]
    revision = "Yes, but only the left fingertips were examined."
    assert send(revision, first["id"]).status_code == 503
    assert client.get(draft_url).json()["draft"]["pending_review"] == first
    second = send(revision, first["id"]).json()["draft"]["pending_review"]
    assert calls[-1]["pending_proposal"]["changes"][0]["text"] == exam.text
    assert second["id"] != first["id"] and second["changes"][0]["after"]["text"] == left.text
    assert send("Yes", first["id"]).status_code == 409
    discarded = send("Discard the proposed wording.", second["id"]).json()["draft"]
    assert "pending_review" not in discarded and discarded["items"] == original and not discarded["can_undo"]
    assert send("Yes", second["id"]).status_code == 409
    third = send(words).json()["draft"]["pending_review"]
    changed = send("Use History instead. This was an imagined exercise.", third["id"]).json()["draft"]
    assert "pending_review" not in changed and changed["items"][-1]["section"] == "history"
    assert "review_confirmation" not in changed["items"][-1] and len(calls) == 5


@pytest.mark.parametrize("wording", ["noticed no difference", "did not feel different", "didn't notice any difference"])
def test_equivalent_comparison_directly_updates_history(visit, monkeypatch, wording):
    client, base, _, ver = visit
    text = f"When asked to imagine touching each fingertip, the patient {wording}."
    monkeypatch.setattr(cloud_notes, "review_turn", lambda *args: turn(edit("history", text, [2, 3])))
    note = client.post(base + "/feedback?provider=openai", json=message(ver, "Document the imagined fingertip check in history.")).json()["draft"]
    assert "pending_review" not in note
    entry = note["items"][-1]
    assert entry["text"] == text and entry["source_ids"] == ["s2", "s3"] and "review_confirmation" not in entry
    assert entry["warnings"] == []


def test_clinician_fact_disagrees_with_side_and_transcript_can_change(visit, monkeypatch):
    client, base, root, ver = visit
    source = notes.read_json(root / "transcript.json")
    source["segments"][0]["text"] = "My left wrist hurts."
    notes.write_json(root / "transcript.json", source)
    _, ver["transcript_version"] = notes.transcript_snapshot(root)
    path = notes.note_file(root, "openai")
    note = notes.read_json(path)
    note["source_version"] = ver["transcript_version"]
    notes.write_json(path, note)
    claimed = "The right wrist hurts."
    monkeypatch.setattr(cloud_notes, "review_turn", lambda *args: turn(edit("history", claimed, [1], fact=claimed)))
    url = base + "/feedback?provider=openai"
    response = client.post(url, json=message(ver, claimed)).json()["draft"]
    warning = response["pending_review"]["changes"][0]
    assert "side" in warning["warning"] and warning["context"][0]["text"] == source["segments"][0]["text"]
    ver["revision"] = response["revision"]
    source["segments"][0]["text"] = "My wrists hurt."
    notes.write_json(root / "transcript.json", source)
    fresh = client.get(base + "?provider=openai").json()
    ver["transcript_version"] = fresh["transcript_version"]
    pending = {"confirmation_id": fresh["draft"]["pending_review"]["id"]}
    assert client.post(url, json={**message(ver, "Yes"), **pending}).status_code == 409
    result = client.post(url, json={**message(ver, "No"), **pending}).json()["draft"]
    assert "pending_review" not in result and result["items"] == fresh["draft"]["items"]


def test_only_a_complete_answer_confirms_and_other_negation_is_preserved():
    for words in ("Yes", "It's okay, do it.", "Confirm the proposed wording.", "Yes, I performed it. Add it."):
        assert confirmation.answer(words) == "confirm"
    for words in ("No", "Don't apply it", "I didn't perform the test."):
        assert confirmation.answer(words) == "discard"
    for words in ("Okay?", "No difference in sensation.", "Yes, but use the left hand.", "Yes and the pulse was 80."):
        assert confirmation.answer(words) is None
    source = [{"speaker": "patient", "text": "My fingertips felt the same."}]
    for text in ("My fingertips felt different.", "My fingertips did not feel the same.", "My fingertips felt the same and no numbness was present."):
        assert any("affirmed or denied" in w for w in notes.evidence_warnings(text, "reported", source))


def test_missing_citation_and_nonspecific_request_cannot_be_confirmed(visit, monkeypatch):
    client, base, _, ver = visit
    changes = iter([edit("examination", "Fingertip sensation was tested.", [99]),
                    edit("examination", "Fingertip sensation was tested.", [2, 3])])
    monkeypatch.setattr(cloud_notes, "review_turn", lambda *args: turn(next(changes)))
    url = base + "/feedback?provider=openai"
    for words in ("Add the fingertip examination.", "Was the examination performed?"):
        draft = client.post(url, json=message(ver, words)).json()["draft"]
        ver["revision"] = draft["revision"]
        assert "pending_review" not in draft and len(draft["items"]) == 1
        assert draft["conversation"][-1]["reply"].endswith("?")


def test_local_qualified_yes_revises_exact_exam_proposal_and_keeps_other_sections(visit, monkeypatch):
    from clinical_assistant import local_review

    client, base, _, ver = visit
    url = base + "/feedback?provider=llama"
    first_words = "Document the fingertip examination and add the Monday call to the plan."
    previous = "The fingertips felt the same on examination."
    corrected = "The patient reported the same sensation on examination of the left fingertips."
    seen = []
    class LocalModel:
        context = 8000
        def review_turn(self, turns, context):
            if context["latest_message"] == first_words:
                return turn(edit("examination", previous, [2, 3]), edit("plan", "Monday phone call.", [4]))
            return local_review.review_turn(self, turns, context)
        def prompt(self, turns, *, instructions, review):
            seen.append(review)
            return "copyedit"
        def complete(self, prompt, prefix, tokens):
            return json.dumps({"text": corrected})
    monkeypatch.setattr(notes, "local_model", LocalModel)
    first = client.post(url, json=message(ver, first_words)).json()["draft"]
    ver["revision"] = first["revision"]
    revised_words = "Yes, but only the left fingertips were examined."
    revised = client.post(url, json={**message(ver, revised_words), "confirmation_id": first["pending_review"]["id"]}).json()["draft"]
    assert revised["items"] == first["items"] and seen[-1]["previous_proposal"] == previous
    changes = {c["after"]["section"]: c for c in revised["pending_review"]["changes"]}
    assert changes["examination"]["after"]["text"] == corrected and changes["examination"]["warning"]
    assert changes["plan"]["after"]["text"] == "Monday phone call." and not changes["plan"]["warning"]
