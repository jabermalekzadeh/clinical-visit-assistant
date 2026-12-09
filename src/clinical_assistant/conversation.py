"""Conversational edits of one working draft, with reversible, source-cited changes."""

import re
from datetime import datetime, timezone
from uuid import uuid4

from . import cloud_notes, confirmation, notes, review
from .note_model import InvalidDraft, SourceConflict
from .speech import inference_lock, write_json


def model_input(note, turns, message, digest):
    points = note["items"]
    sources = [s for s in turns if s["speaker"] in ("doctor", "patient") and s["text"].strip()]
    for fact in dict.fromkeys(f for p in points for f in p.get("clarifications", ())):
        sources.append({"speaker": "clinician clarification", "text": fact})
    entries = []
    for i, p in enumerate(points, 1):
        numbers = [n for n, s in enumerate(sources, 1) if s.get("id") in p["source_ids"]
                   or (s["speaker"] == "clinician clarification" and s["text"] in p.get("clarifications", ()))]
        entries.append({"entry": i, "section": review.EARLIER.get(p["section"], p["section"]),
                        "text": p["text"], "sources": numbers})
    numbers_by_id = {p["id"]: i for i, p in enumerate(points, 1)}
    history = []
    last_entries = []
    for turn in note.get("review_history", ()):
        if turn["source_version"] != digest or turn.get("undone") or turn.get("undo"):
            continue
        touched = [numbers_by_id[c["after"]["id"]] for c in turn["changes"]
                   if c["after"] and c["after"]["id"] in numbers_by_id]
        if turn["changes"]:
            last_entries = touched
        history.append({"doctor": turn["doctor"], "assistant": turn["reply"], "entries": touched})
    relevant = {s["id"] for s in review.correction_sources(turns, None, message, [])}
    priority = {n for n, s in enumerate(sources, 1) if s.get("id") in relevant or "id" not in s}
    for i in last_entries:
        priority.update(entries[i - 1]["sources"])
    context = {"entries": entries, "last_changed_entries": last_entries, "conversation": history[-8:],
               "relevant_sources": sorted(priority), "latest_message": message}
    return sources, context


def clinician_source(quote, message):
    """Keep the original declarative clause, including qualifiers, as the source."""
    for sentence in notes.sentences(message):
        for clause in re.split(r";|,\s*(?=I\s)|,?\s+(?:and|also)\s+(?=(?:I|add|move|remove|check|update|change|document)\b)",
                               sentence, flags=re.I):
            words = clause.strip()
            if not words or notes.asks_question(words) or re.search(
                    r"\b(whether|did I|did we|check again|check for|please check)\b", words, re.I):
                continue
            fact = re.sub(r"^(?:(?:please\s+)?(?:add|document|record|include)\s+that|I confirm(?:\s+that)?)\s+",
                          "", words, flags=re.I)
            if re.match(r"^(please|check|recheck|add|document|include|move|remove|imagine|suppose|what|could|if)\b",
                        fact, re.I):
                continue
            if notes.match_text(quote) in {notes.match_text(words), notes.match_text(fact)}:
                return fact
    raise SourceConflict("The proposed finding is not stated in those words in your feedback. Can you confirm the wording shown?")


def proposed_point(edit, old, section, sources, turns, message):
    if any(n < 1 or n > len(sources) for n in edit.sources):
        raise InvalidDraft("A citation did not identify a source. Which passage should I use?")
    cited = [sources[n - 1] for n in edit.sources]
    point_id = old["id"] if old else uuid4().hex
    context = confirmation.context_for(edit.text, turns, cited)
    prior = old.get("review_confirmation") if old else None
    same_confirmation = prior and section == prior["section"] and (
        notes.match_text(notes.comparison_text(edit.text)) == notes.match_text(notes.comparison_text(prior["text"])))
    try:
        if edit.section == "examination" and not same_confirmation:
            warning = confirmation.examination_warning(edit.text, context)
            if warning:
                raise SourceConflict(warning)
        if edit.source_warning:
            raise SourceConflict(edit.source_warning)
        evidence = sources
        fact = clinician_source(edit.fact, message) if edit.fact else ""
        if fact:
            disagreement = confirmation.conflicting_declaration(fact, edit.section, context)
            if disagreement:
                raise SourceConflict(disagreement)
            evidence = [*sources, {"speaker": "clinician clarification", "text": fact}]
            edit = edit.model_copy(update={"sources": sorted(set([*edit.sources, len(evidence)]))})
        point = review.correction_point(edit, evidence, turns, section, edit.section, old["id"] if old else None, fact)
        validate_sources(point, edit.section, turns)
        if prior and prior["text"] in point["clarifications"]:
            point["review_confirmation"] = prior
        return point, {}
    except SourceConflict as error:
        if not confirmation.requested_statement(message):
            raise InvalidDraft("What specific wording or finding would you like to document?") from error
        # The transcript is context for the discrepancy. Only the clinician's later
        # explicit decision can be the source for this exact wording.
        point = {"id": point_id, "section": section, "text": edit.text, "source_ids": [], "clarifications": []}
        return point, {"warning": str(error), "context": context}


def plan_changes(note, result, turns, sources, message, provider):
    original = note["items"]
    by_id = {p["id"]: p for p in original}
    touched = set()
    changes = []
    for edit in result.changes:
        if edit.entry > len(original) or (edit.entry and edit.entry in touched):
            raise InvalidDraft("Which entry should I revise, and what should it say?")
        touched.add(edit.entry)
        old = original[edit.entry - 1] if edit.entry else None
        section = edit.section if provider else {"reason": "reported", "history": "reported", "examination": "findings",
                                                "assessment": "findings", "plan": "plan"}[edit.section]
        point = None
        conflict = {}
        if edit.text and notes.match_text(edit.text) != "not documented":
            point, conflict = proposed_point(edit, old, section, sources, turns, message)
            if (old and old["section"] == section and notes.match_text(old["text"]) == notes.match_text(point["text"])
                    and old["source_ids"] == point["source_ids"] and old.get("clarifications", []) == point["clarifications"]):
                continue
            if not old and any(p["section"] == section and notes.match_text(p["text"]) == notes.match_text(point["text"])
                               for p in by_id.values()):
                continue
        elif edit.text and not old:
            continue
        if not point and not old:
            raise InvalidDraft("Which existing entry would you like to remove?")
        if not point and not re.search(r"\b(remove|delete|omit|clear|strike|incorrect|wrong|unsupported|recheck|never|didn['’]t)\b|\btake out\b|\bnot (?:done|performed|documented|correct)\b|\bcheck.{0,30}again\b", message, re.I):
            raise InvalidDraft("Should I remove that entry, or would you like to revise its wording?")
        if point:
            by_id[point["id"]] = point
        else:
            del by_id[old["id"]]
        changes.append({"before": old, "after": point, "index": edit.entry - 1, **conflict})
    return changes


def validate_sources(point, section, turns):
    """Keep edits tied to the attributed evidence before updating the working note."""
    cited = [s for s in turns if s["id"] in point["source_ids"]]
    facts = point.get("clarifications", [])
    stated = " ".join([*(s["text"] for s in cited), *facts])
    terms = notes.support_terms(notes.comparison_text(point["text"]))
    if point.get("generation_warnings"):
        raise SourceConflict("What statement supports the cause described in this entry?")
    elsewhere = " ".join(s["text"] for s in turns if s["id"] not in point["source_ids"])
    missing = (terms & notes.support_terms(notes.comparison_text(elsewhere))) - notes.support_terms(notes.comparison_text(stated))
    if missing - {"feel", "same", "said", "told", "then", "ask", "prompt"}:
        raise SourceConflict("Which part of the visit supports the detail you want to add?")
    role = "patient" if section in ("reason", "history") else "doctor"
    attributed = [s["text"] for s in cited if s["speaker"] == role]
    declarations = notes.declarations if role == "patient" else notes.doctor_statements
    clauses = [p for line in attributed + facts for p in declarations(line)]
    if section == "examination":
        clauses = [p for p in clauses if not review.PROPOSED_EXAM.search(p)]
    if section == "assessment":
        clauses = [p for p in clauses if not re.search(r"\b(imagine|will|going to|let['’]s|follow.up)\b|['’]ll\b", p, re.I)]
    if not any(terms & notes.support_terms(notes.comparison_text(p)) for p in clauses):
        if role == "patient" and any(review.reply_needs_prompt(p) for p in clauses) and terms & notes.support_terms(notes.comparison_text(stated)):
            return
        raise SourceConflict(f"Which finding or statement should support the {section} entry?")
    if section == "assessment":
        extra = terms - notes.support_terms(" ".join(clauses)) - {
            "assess", "assessment", "diagnosis", "impression", "consistent", "suspect", "possible", "likely", "stated"}
        if extra:
            raise SourceConflict("What was your stated clinical impression, in your own words?")
    if section == "plan" and any("conditional or completed" in warning for warning in
                                 notes.evidence_warnings(point["text"], "plan", cited + [{"speaker": "doctor", "text": f} for f in facts])):
        raise SourceConflict("Was this action planned, conditional, or already completed?")


def model_response(provider, sources, context, api_key):
    dialogue = [(i, s["speaker"], s["text"]) for i, s in enumerate(sources, 1)]
    if provider == "openai":
        return cloud_notes.review_turn(dialogue, context, api_key)
    with notes.model_lock:
        model = notes.local_model()
        try:
            return model.review_turn(dialogue, context)
        except RuntimeError:
            if getattr(model, "device", None) != "mps":
                raise
            model.use_cpu()
            return model.review_turn(dialogue, context)


def revise_proposal(pending, changes, message):
    remaining = list(pending["changes"])
    redirects = re.search(r"\b(?:instead|rather|move|reclassify|belongs)\b", message, re.I)
    for change in changes:
        updated = change["after"] or change["before"]
        matches = []
        for earlier in remaining:
            previous = earlier["after"] or earlier["before"]
            if change["before"] and earlier["before"]:
                related = change["before"]["id"] == earlier["before"]["id"]
            else:
                related = (previous["section"] == updated["section"] and
                           confirmation.topic_overlap(confirmation.topics(previous["text"]), updated["text"]))
            if related:
                matches.append(earlier)
        if not matches and redirects and len(pending["changes"]) == len(changes) == 1:
            matches = remaining
        if len(matches) != 1:
            continue
        earlier = matches[0]
        remaining.remove(earlier)
        old = earlier["after"]
        if old and change["after"] and earlier.get("warning") and not change.get("warning") and (
                old["section"] == updated["section"] and
                notes.match_text(notes.comparison_text(old["text"])) == notes.match_text(notes.comparison_text(updated["text"]))):
            change["after"] = {k: updated[k] for k in ("id", "section", "text")}
            change["after"].update(source_ids=[], clarifications=[])
            change.update(context=earlier["context"], warning=earlier["warning"])
    return remaining + changes


def review_message(note, turns, digest, provider, message, api_key):
    sources, context = model_input(note, turns, message, digest)
    pending = note.get("pending_review")
    if pending:
        context["pending_proposal"] = {
            "request": pending["request"],
            "changes": [{"entry": c["index"] + 1,
                         "section": review.EARLIER.get((c["after"] or c["before"])["section"], (c["after"] or c["before"])["section"]),
                         "text": c["after"]["text"] if c["after"] else "", "warning": c.get("warning", "")}
                        for c in pending["changes"]]}
    result = model_response(provider, sources, context, api_key)
    try:
        changes = plan_changes(note, result, turns, sources, message, provider)
    except InvalidDraft as error:
        return [], str(error)
    if pending and changes:
        changes = revise_proposal(pending, changes, message)
    if any(c.get("warning") for c in changes):
        note["pending_review"] = {"id": str(uuid4()), "source_version": digest, "request": message, "changes": changes}
        return [], "Please review the proposed wording. Can you confirm it?"
    if changes:
        note.pop("pending_review", None)
        return changes, "I updated the working note."
    if result.changes:
        return [], "That wording is already in the working note."
    reply = result.reply.strip() or "Which detail would you like me to change?"
    if re.search(r"\b(?:I|we) (?:have |already )?(?:added|changed|updated|removed|revised)\b", reply, re.I):
        reply = "Which wording would you like me to change?"
    return [], reply


def confirmed_changes(pending, message):
    changes = []
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for candidate in pending["changes"]:
        change = {k: candidate[k] for k in ("before", "after", "index")}
        if candidate.get("warning"):
            point = dict(change["after"])
            point["clarifications"] = [point["text"]]
            point["review_confirmation"] = {
                "proposal_id": pending["id"], "text": point["text"], "section": point["section"], "response": message,
                "time": at, "warning": candidate["warning"], "context": candidate["context"]}
            change["after"] = point
        changes.append(change)
    return changes


def feedback(visit, provider, revision, version, message_id, message, api_key, confirmation_id=None):
    with notes.note_lock(visit):
        notes.require_unsigned(visit)
        path = notes.note_file(visit, provider)
        if path.is_file():
            saved = notes.read_json(path)
            for event in reversed(saved.get("review_history", ())):
                if event["id"] == message_id:
                    if (event["doctor"], event["base_revision"], event["source_version"], event.get("confirmation_id")) != (
                            message, revision, version, confirmation_id):
                        raise notes.DraftConflict("This feedback request has changed. Reopen the working note.")
                    turns, digest = notes.transcript_snapshot(visit)
                    return notes.view(saved, turns, digest)
        path, note, turns, digest = notes.checked_draft(visit, provider, revision, version)
        notes.require_no_proposal(note, allow_confirmation=True)
        pending = note.get("pending_review")
        if confirmation_id != (pending["id"] if pending else None):
            raise notes.DraftConflict("The displayed proposal has changed. Reopen the draft to see the current wording.")
        decision = confirmation.answer(message)
        if (note["source_version"] != digest or (pending and pending["source_version"] != digest)) and not (
                pending and decision == "discard"):
            raise notes.DraftConflict("The transcript changed. Discard any old proposal and review the current draft first.")
        changes = []
        if pending and decision:
            if decision == "confirm":
                changes = confirmed_changes(pending, message)
                reply = "I applied the wording you confirmed."
            else:
                reply = "I discarded the proposed change."
            del note["pending_review"]
        elif decision and not pending and (not note.get("review_history") or
                note["review_history"][-1].get("confirmation_id") or
                "conflicts with its sources" in note["review_history"][-1]["reply"]):
            reply = "There is no displayed proposal to confirm. What wording would you like me to review?"
        else:
            changes, reply = review_message(note, turns, digest, provider, message, api_key)
        with inference_lock:
            if notes.transcript_snapshot(visit)[1] != digest:
                raise notes.DraftConflict("The transcript changed while reviewing. Reopen the visit before retrying.")
            history = note.setdefault("review_history", [])
            if changes:
                points = {p["id"]: p for p in note["items"]}
                for change in changes:
                    if change["after"]:
                        points[change["after"]["id"]] = change["after"]
                    else:
                        del points[change["before"]["id"]]
                note["items"] = list(points.values())
                note.setdefault("undo_turns", []).append(len(history))
                note["edited"] = True
            event = {"id": message_id, "base_revision": revision, "source_version": digest,
                     "doctor": message, "reply": reply, "changes": changes}
            if confirmation_id:
                event["confirmation_id"] = confirmation_id
            history.append(event)
            note["revision"] = revision + 1
            return notes.view(write_json(path, note), turns, digest)


def undo(visit, provider, revision, version):
    with notes.note_lock(visit), inference_lock:
        path, note, turns, digest = notes.checked_draft(visit, provider, revision, version)
        notes.require_no_proposal(note)
        if not note.get("undo_turns") or note["source_version"] != digest:
            raise notes.DraftConflict("There is no current conversational change to undo.")
        history = note["review_history"]
        event = history[note["undo_turns"].pop()]
        changed_ids = {c["after"]["id"] for c in event["changes"] if c["after"]}
        restored = [p for p in note["items"] if p["id"] not in changed_ids]
        for c in sorted(event["changes"], key=lambda change: change["index"]):
            if c["before"]:
                restored.insert(c["index"], c["before"])
        event["undone"] = True
        reversed_changes = [{"before": c["after"], "after": c["before"], "index": c["index"]} for c in event["changes"]]
        history.append({"id": uuid4().hex, "base_revision": revision, "source_version": digest, "doctor": "Undo last change",
                        "reply": "I restored the previous wording.", "changes": reversed_changes, "undo": True})
        note.update(items=restored, revision=revision + 1)
        return notes.view(write_json(path, note), turns, digest)
