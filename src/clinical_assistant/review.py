"""Model-assisted corrections and sign-off for a single visit note."""

import re
from datetime import datetime, timezone
from uuid import uuid4

from . import cloud_notes, notes
from .note_model import CORRECTION_SYSTEM, InvalidDraft, SourceConflict
from .speech import inference_lock, write_json


NARRATIVE = {"reason", "history", "examination", "assessment", "plan"}
EARLIER = {"reported": "history", "findings": "examination", "plan": "plan"}
PROPOSED_EXAM = re.compile(r"\b(imagine|usually|would|will|could|might|should|plan to|going to|let['’]s)\b|['’](?:ll|d)\b", re.I)
EDIT_WORDS = set("add answer ask change check clarify correct current detail edit entry exercise include make missing new please request response rewrite said section sentence state update wording".split())


def reply_needs_prompt(text):
    return (notes.short_answer(text) or notes.needs_question(text) or
            (len(text.split()) <= 10 and re.search(r"\b(same|different|equal|unchanged|no change)\b", text, re.I)))


def correction_sources(turns, target, instruction, facts):
    speech = [s for s in turns if s["speaker"] in ("doctor", "patient") and s["text"].strip()]
    terms = notes.support_terms(instruction) - EDIT_WORDS
    selected = set()
    for i, s in enumerate(speech):
        joined = re.sub(r"[^a-z]", "", s["text"].lower())
        if terms & notes.support_terms(s["text"]) or any(len(t) >= 6 and t in joined for t in terms):
            selected.add(i)
    if target:
        selected.update(i for i, s in enumerate(speech) if s["id"] in target["source_ids"])
    if not selected and not facts:
        return speech
    # Keep whole question/answer exchanges when ASR split either speaker over several turns.
    for i in tuple(selected):
        j = i
        if speech[i]["speaker"] == "doctor" or reply_needs_prompt(speech[i]["text"]):
            while j > 0 and speech[j - 1]["speaker"] == "doctor":
                j -= 1
                selected.add(j)
        if speech[i]["speaker"] == "doctor":
            j = i + 1
            while j < len(speech) and speech[j]["speaker"] == "doctor":
                selected.add(j)
                j += 1
            while j < len(speech) and speech[j]["speaker"] == "patient":
                selected.add(j)
                j += 1
    return [s for i, s in enumerate(speech) if i in selected]


def qualify_imagined_reply(text, transcript, turns, adding):
    if re.search(r"\b(imagin\w*|hypothetical\w*)\b", text, re.I):
        return text
    patients = [s for s in transcript if s["speaker"] == "patient" and reply_needs_prompt(s["text"])]
    if len(patients) != 1:
        return text
    answer = patients[0]
    i = next(i for i, s in enumerate(turns) if s["id"] == answer["id"])
    j = i
    while j > 0 and turns[j - 1]["speaker"] == "doctor":
        j -= 1
    prompt = " ".join(s["text"] for s in turns[j:i])
    imagined = re.search(r"\bimagine\s+([^,.!?;]+)", prompt, re.I)
    if not imagined:
        return text
    # A short answer to an imagined action must retain that condition. Quote the actual
    # reply if the model dropped it from an addition with just this exchange as evidence.
    exchange_ids = {s["id"] for s in turns[j:i + 1]}
    if adding and notes.support_terms(answer["text"]) and all(s["id"] in exchange_ids for s in transcript):
        return f'When asked to imagine {imagined[1].strip()}, the patient replied, “{answer["text"]}”'
    raise SourceConflict("The recording describes an imagined exercise. Can you confirm the wording shown?")


def build_proposal(turns, note, section, target_id, instruction, clarification, provider, api_key):
    allowed = NARRATIVE if provider else EARLIER.keys()
    if section not in allowed:
        raise InvalidDraft("Choose a section in this draft.")
    canonical = section if provider else EARLIER[section]
    entries = [p for p in note["items"] if p["section"] == section]
    target = next((p for p in entries if p["id"] == target_id), None)
    if target_id is not None and target is None:
        raise notes.DraftConflict("The selected entry changed. Reopen this visit.")
    facts = list(target.get("clarifications", ())) if target else []
    if clarification and clarification not in facts:
        facts.append(clarification)
    sources = correction_sources(turns, target, instruction, facts)
    sources.extend({"speaker": "clinician clarification", "text": fact} for fact in facts)
    if not sources:
        raise InvalidDraft("This correction needs a transcript source or a clinician clarification.")
    dialogue = [(i, s["speaker"], s["text"]) for i, s in enumerate(sources, 1)]
    request = {"section": canonical, "current_entry": target["text"] if target else "",
               "other_entries_in_section": [p["text"] for p in entries if p is not target], "instruction": instruction}
    if target:
        request["current_sources"] = [i for i, s in enumerate(sources, 1)
                                      if s.get("id") in target["source_ids"] or s["text"] in target.get("clarifications", ())]
    if provider == "openai":
        suggestions = cloud_notes.suggest(dialogue, api_key, instructions=CORRECTION_SYSTEM, review=request)
    else:
        with notes.model_lock:
            model = notes.local_model()
            try:
                suggestions = model.suggest(dialogue, narrative=True, instructions=CORRECTION_SYSTEM, review=request)
            except RuntimeError:
                if getattr(model, "device", None) != "mps":
                    raise
                model.use_cpu()
                suggestions = model.suggest(dialogue, narrative=True, instructions=CORRECTION_SYSTEM, review=request)
    if len(suggestions) != 1 or suggestions[0].section != canonical:
        raise InvalidDraft("The model could not produce one supported correction for this entry. Make the request more specific or supply a clinician clarification.")
    point = correction_point(suggestions[0], sources, turns, section, canonical, target_id, clarification)
    if any(notes.match_text(point["text"]) == notes.match_text(p["text"]) for p in entries):
        raise InvalidDraft("This wording is already in the section. Describe what should change.")
    return {"id": uuid4().hex, "target_id": target_id, "instruction": instruction, "point": point}


def correction_point(item, sources, turns, section, canonical, target_id, clarification):
    if any(n < 1 or n > len(sources) for n in item.sources):
        raise InvalidDraft("The model returned an unavailable source. Request the correction again.")
    if not item.sources:
        raise SourceConflict("There is no cited finding for this entry. Can you confirm it from the visit?")
    cited = [sources[n - 1] for n in sorted(set(item.sources))]
    clarifications = [s["text"] for s in cited if s["speaker"] == "clinician clarification"]
    if clarification and clarification not in clarifications:
        raise InvalidDraft("The proposal did not cite your clinical clarification. Rephrase the request and retry.")
    transcript = [s for s in cited if s["speaker"] != "clinician clarification"]
    role = "patient" if canonical in ("reason", "history") else "doctor"
    text = item.text
    if role == "patient":
        ids = {s["id"] for s in transcript}
        for i, turn in enumerate(turns):
            if turn["id"] not in ids or turn["speaker"] != "patient" or not reply_needs_prompt(turn["text"]):
                continue
            j = i - 1
            while j >= 0 and turns[j]["speaker"] == "doctor":
                ids.add(turns[j]["id"])
                j -= 1
        transcript = [s for s in turns if s["id"] in ids]
        if not clarifications:
            text = qualify_imagined_reply(text, transcript, turns, adding=target_id is None)
    declarations = notes.declarations if role == "patient" else notes.doctor_statements
    statements = [p for s in transcript if s["speaker"] == role for p in declarations(s["text"])]
    statements.extend(p for fact in clarifications for p in notes.declarations(fact))
    if role == "patient" and not clarifications and statements and all(
        re.fullmatch(r"(?:yes|no|yeah|correct|right)[.! ]*", p, re.I) for p in statements
    ):
        questions = [p for s in transcript if s["speaker"] == "doctor"
                     for p in notes.sentences(s["text"]) if notes.asks_question(p)]
        if len(questions) != 1 or re.search(r"\b(?:or|and)\b", questions[0], re.I):
            raise SourceConflict("The brief reply does not establish which question it answers. Can you confirm the proposed detail?")
    if canonical == "examination":
        statements = [p for p in statements if not PROPOSED_EXAM.search(p)]
    if not statements:
        raise SourceConflict("The cited speakers do not establish this finding. Can you confirm the proposed wording?")
    # Use written clarifications as explicit evidence for quantity, side and negation checks.
    # They retain their true source in the stored note and never receive an audio timestamp.
    evidence = transcript + [{"speaker": role, "text": f} for f in clarifications]
    warnings = notes.evidence_warnings(text, notes.evidence_section(canonical), evidence)
    for warning in warnings:
        if "number and its unit" in warning:
            raise SourceConflict("The quantity or unit in the proposal differs from its source. Can you confirm the proposed value?")
        if "left or right" in warning:
            raise SourceConflict("The proposed side differs from its source. Can you confirm the side shown?")
        if "affirmed or denied" in warning:
            raise SourceConflict("The wording changes what the speaker reported or denied. Can you confirm the proposed finding?")
    point = {"id": target_id or uuid4().hex, "section": section, "text": text,
             "source_ids": [s["id"] for s in transcript], "clarifications": clarifications}
    causal = r"\b(caus(?:e|ed|es|al|ative)|due to)\b"
    if re.search(causal, text, re.I) and not re.search(causal, " ".join(statements), re.I):
        point["generation_warnings"] = ["The proposal states a cause. Check whether the sources establish that relationship."]
    return point


def propose(visit, provider, revision, version, section, target_id, instruction, clarification, api_key):
    with notes.note_lock(visit):
        path, note, turns, digest = notes.checked_draft(visit, provider, revision, version)
        notes.require_no_proposal(note)
        if note["source_version"] != digest:
            raise notes.DraftConflict("Review the changed transcript and update or save the draft before requesting a correction.")
        proposal = build_proposal(turns, note, section, target_id, instruction, clarification, provider, api_key)
        with inference_lock:
            if notes.transcript_snapshot(visit)[1] != digest:
                raise notes.DraftConflict("The transcript changed during generation. Reopen the visit before retrying.")
            note.update(proposal=proposal, revision=revision + 1)
            return notes.view(write_json(path, note), turns, digest)


def decide(visit, provider, revision, version, proposal_id, accept):
    with notes.note_lock(visit), inference_lock:
        path, note, turns, digest = notes.checked_draft(visit, provider, revision, version)
        proposal = note.get("proposal")
        if not proposal or proposal["id"] != proposal_id:
            raise notes.DraftConflict("This proposal changed or was already reviewed. Reopen the visit.")
        if accept:
            if note["source_version"] != digest:
                raise notes.DraftConflict("The transcript changed. Discard this proposal and check the new transcript.")
            point = proposal["point"]
            if proposal["target_id"]:
                note["items"] = [point if p["id"] == proposal["target_id"] else p for p in note["items"]]
            else:
                note["items"].append(point)
            note["edited"] = True
            note.pop("undo_turns", None)
        del note["proposal"]
        note["revision"] += 1
        return notes.view(write_json(path, note), turns, digest)


def sign(visit, provider, revision, version, signer):
    with notes.note_lock(visit), inference_lock:
        _, note, turns, digest = notes.checked_draft(visit, provider, revision, version)
        notes.require_no_proposal(note)
        if not note["items"] or note["source_version"] != digest:
            raise notes.DraftConflict("Signing requires a reviewed, nonempty draft based on the current transcript.")
        envelope = notes.view(note, turns, digest)
        final = envelope["draft"]
        final.pop("conversation", None)
        final.pop("can_undo", None)
        if any(len(p["source_ids"]) != len(p["evidence"]) for p in final["items"]):
            raise notes.DraftConflict("A cited turn is missing. Review the affected entry before signing.")
        final.update(status="signed", stale=False, signed_by=signer,
                     signed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        # Freeze the reviewed wording and its evidence together in one atomic write.
        return write_json(visit / "signed-note.json", envelope)
