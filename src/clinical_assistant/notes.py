"""Editable drafts for one visit, with citations to its saved transcript."""

import fcntl
import hashlib
import json
import re
from contextlib import contextmanager
from threading import Lock
from uuid import uuid4

from . import cloud_notes
from .note_model import HISTORY_SYSTEM, NARRATIVE_SYSTEM, InvalidDraft, local_model
from .speech import identify_segments, inference_lock, read_json, write_json


model_lock = Lock()
NARRATIVE_VERSION = 3
NEGATIVE = re.compile(r"\b(no|not|never|without|denies|denied|absent|cannot|unable|negative for)\b|n['’]t\b", re.I)
SAME_COMPARISON = re.compile(
    r"\b(?:no (?:noticeable |perceptible )?(?:difference|change)s?"
    r"|(?:did not|didn['’]t|does not|doesn['’]t|could not|couldn['’]t) "
    r"(?:(?:feel|notice|detect|perceive|tell) (?:any |a |the )?(?:difference|change)|(?:feel|look|seem) (?:any )?different)"
    r"|(?:was|were|is|are) (?:no|not) (?:any )?different|unchanged)\b", re.I)
QUESTION = re.compile(r"^(?:what|which|when|where|why|how|any\b|(?:did|do|does|can|could|have|has|is|are|was|were)\s+(?:you|the|there|it|that|either|both))\b", re.I)
DESCRIPTIVE_CLAUSE = re.compile(r"^(?:when|where|what|how)\s+(?:i|we|my|our|it|[a-z]+ing)\b", re.I)
FILLER = re.compile(r"^(okay|ok|of course|sure|hello|hi|thank you|thanks)[.!]?$", re.I)
DOCTOR_LEAD_IN = re.compile(r"^(?:(?:all right|got it|right|yeah|yes|no|okay|ok|uh huh|so|and|well|um|uh)\b[\s,.!…-]*)+", re.I)
ACKNOWLEDGMENT = re.compile(r"(?:huh|hmm+|uh[- ]huh|(?:hmm[, ]*)?thanks?(?: for (?:explaining|telling me)(?: that)?)?|"
                            r"i(?:['’]ll| will) keep (?:it|that) in mind)[.! ]*", re.I)
SIDE = re.compile(r"\b(left|right|bilateral)\b", re.I)
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBER = re.compile(r"\b(?:\d+(?:[.,]\d+)?|" + "|".join(NUMBER_WORDS) + r")\b", re.I)
UNIT = re.compile(r"^\s*(day|week|month|year|hour|minute|mg|ml|cm|mm|kg|percent|degree)s?\b|^\s*(%)", re.I)
NOTE_WORDS = set("""that this their them they with from when while after about into during since
patient patients doctor clinician reported reports report says stated experiencing experiences experienced
noted noticed observed examination described describes notes symptoms symptom upon having have been
will would proposed discussed agrees also which were there when using doing""".split())


class DraftConflict(ValueError):
    pass


def sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]


def asks_question(phrase):
    return phrase.endswith("?") or bool(QUESTION.match(phrase) and not DESCRIPTIVE_CLAUSE.match(phrase))


def declarations(text):
    return [p for p in sentences(text) if not asks_question(p) and not FILLER.fullmatch(p)]


def question(text):
    return not declarations(text)


def short_answer(text):
    return len(text.split()) <= 3 or bool(re.match(r"^(yes|no|a little|the [a-z]+ one)\b", text.strip(), re.I))


def amounts(text):
    text = re.sub(r"\ban?\s+(?=(?:day|week|month|year|hour|minute)\b)", "one ", text.lower())
    result = set()
    for token in NUMBER.finditer(text):
        value = token[0].lower()
        value = str(NUMBER_WORDS.index(value)) if value in NUMBER_WORDS else value.replace(",", ".")
        unit = UNIT.match(text[token.end():])
        result.add((value, (unit.group(1) or "percent").lower() if unit else ""))
    return result


def content_terms(text):
    terms = set()
    for word in re.findall(r"\b[a-z]{4,}\b", text.lower()):
        if word in NOTE_WORDS or word in NUMBER_WORDS:
            continue
        if word in {"pain", "painful", "hurt", "hurts", "hurting", "sore", "ache", "aches", "aching"}:
            word = "pain"
        elif word in {"fall", "fell", "fallen", "falling"}:
            word = "fall"
        else:
            word = re.sub(r"(ing|ed|s)$", "", word)
        terms.add(word)
    return terms


def comparison_text(text):
    """Normalize a comparative statement without discarding negation of other findings."""
    text = re.sub(r"\b(?:not|wasn['’]t|weren['’]t|isn['’]t) (?:the )?same\b", "different", text, flags=re.I)
    return SAME_COMPARISON.sub("same", text)


def comparison_terms(text):
    """Match vocabulary used to describe a comparison in the encounter and in the note."""
    text = re.sub(r"\bfinger[ -]+tips?\b", "fingertip", text, flags=re.I)
    text = re.sub(r"\bimagin(?:e|ed|ing)\b", "imagine", text, flags=re.I)
    text = re.sub(r"\b(?:feel(?:s|ing)?|felt|sensations?)\b", "sensation", text, flags=re.I)
    return content_terms(text) - {"ask", "prompt", "test", "exercise", "repli", "answer"}


def evidence_warnings(text, section, sources):
    role = "patient" if section == "reported" else "doctor"
    statements = [comparison_text(p) for s in sources if s["speaker"] == role for p in declarations(s["text"])]
    if not statements:
        return ["Check the speaker and whether a question was answered."]
    evidence = " ".join(statements)
    if any(re.match(r"^(?:yes|correct|exactly|that's right)\b", s.strip(), re.I) for s in statements):
        evidence += " " + " ".join(s["text"] for s in sources if question(s["text"]))
    warnings = []
    if set(SIDE.findall(text.lower())) - set(SIDE.findall(evidence.lower())):
        warnings.append("Check left or right against the cited words.")
    source_amounts = amounts(evidence)
    if any((value, unit) not in source_amounts and (unit or all(v != value for v, _ in source_amounts))
           for value, unit in amounts(text)):
        warnings.append("Check the number and its unit against the cited words.")
    text = comparison_text(text)
    boundary = r";|\bbut\b|\band\s+(?=(?:no|not|without|denies|denied)\b)"
    fragments = [f.strip() for s in statements for f in re.split(boundary, s, flags=re.I) if f.strip()]
    # Compare relevant clauses so "no fever, but my knee hurts" can support either statement.
    stop = {"patient", "doctor", "reports", "reported", "denies", "there", "have", "with", "says", "been", "does"}
    for clause in (c for s in sentences(text) for c in re.split(boundary, s, flags=re.I) if c.strip()):
        terms = set(re.findall(r"\b[a-z]{4,}\b", clause.lower())) - stop
        related = [f for f in fragments if terms.intersection(re.findall(r"\b[a-z]{4,}\b", f.lower()))] or fragments
        comparison = terms & {"same", "different"}
        evidence_comparison = set(re.findall(r"\b(?:same|different)\b", " ".join(related).lower()))
        if (comparison and evidence_comparison and comparison.isdisjoint(evidence_comparison)
                or related and all(bool(NEGATIVE.search(f)) != bool(NEGATIVE.search(clause)) for f in related)):
            warnings.append("Check whether the speaker affirmed or denied this point.")
            break
    if section == "plan":
        conditional = re.search(r"\b(if|unless|depending)\b", evidence, re.I)
        completed = re.search(r"\b(arranged|ordered|performed|prescribed|scheduled|completed)\b", text, re.I)
        planned = r"\b(will|would|may|might|could|plan\w*|propos\w*|discuss\w*|consider\w*|intend\w*)\b"
        if (conditional and not re.search(r"\b(if|unless|depending|conditional)\b", text, re.I)) or (
            completed and re.search(planned, evidence, re.I) and not re.search(planned, text, re.I)
        ):
            warnings.append("Check whether this action was proposed, conditional or completed.")
    if not warnings:
        recorded = comparison_text(" ".join(s["text"] for s in sources))
        compare = r"\b(?:same|different)\b"
        terms = comparison_terms if re.search(compare, text, re.I) and re.search(compare, recorded, re.I) else content_terms
        if terms(text) - terms(recorded):
            warnings.append("Check wording that could not be matched to the cited words.")
    return warnings


def transcript_snapshot(visit):
    if not visit.is_dir():
        raise FileNotFoundError("This visit could not be found.")
    path = visit / "transcript.json"
    if not path.is_file():
        raise DraftConflict("Finish transcription before generating a note.")
    doc = identify_segments(read_json(path))
    turns = [{k: s[k] for k in ("id", "speaker", "text", "start", "end")} for s in doc["segments"]]
    digest = hashlib.sha256(json.dumps(turns, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return turns, digest


@contextmanager
def note_lock(visit):
    if not visit.is_dir():
        raise FileNotFoundError("This visit could not be found.")
    # Both model drafts share one final signed note for the visit.
    with (visit / ".visit-note.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def note_file(visit, provider):
    names = {None: "draft-note.json", "llama": "draft-note-llama.json", "openai": "draft-note-openai.json"}
    return visit / names[provider]


def evidence_section(section):
    return {"reason": "reported", "history": "reported", "examination": "findings",
            "assessment": "findings"}.get(section, section)


def require_unsigned(visit):
    if (visit / "signed-note.json").is_file():
        raise DraftConflict("This visit note has been signed. Reopen it to see the final note.")


def checked_draft(visit, provider, revision, transcript_version):
    require_unsigned(visit)
    turns, digest = transcript_snapshot(visit)
    path = note_file(visit, provider)
    if not path.is_file():
        raise DraftConflict("Generate a draft for this model first.")
    note = read_json(path)
    if revision != note["revision"] or transcript_version != digest:
        raise DraftConflict("The draft or transcript changed. Reopen this visit to review the current version.")
    return path, note, turns, digest


def require_no_proposal(note, *, allow_confirmation=False):
    if note.get("proposal"):
        raise DraftConflict("Accept or discard the proposed correction first.")
    if note.get("pending_review") and not allow_confirmation:
        raise DraftConflict("Confirm or discard the displayed wording first.")


def needs_update(note, digest):
    return (note["source_version"] != digest or
            bool(note.get("provider") and not note["edited"] and note.get("format_version") != NARRATIVE_VERSION))


def point_view(point, by_id):
    evidence = [by_id[i] for i in point["source_ids"] if i in by_id]
    warnings = list(point.get("generation_warnings", ()))
    if len(evidence) != len(point["source_ids"]):
        warnings.append("A cited turn has changed. Check this point against the transcript.")
    if not point.get("generation_warnings") and not point.get("clarifications"):
        warnings.extend(evidence_warnings(point["text"], evidence_section(point["section"]), evidence))
    return {**point, "evidence": evidence, "warnings": warnings}


def view(note, turns, digest):
    by_id = {s["id"]: s for s in turns}
    envelope = {"draft": None, "transcript_version": digest,
                "unassigned": sum(s["speaker"] not in ("doctor", "patient") for s in turns)}
    if note is None:
        return envelope
    items = [point_view(point, by_id) for point in note["items"]]
    review_evidence = {section: [by_id[i] for i in ids if i in by_id and by_id[i]["speaker"] == "patient"]
                       for section, ids in note.get("review_sources", {}).items()}
    public = {key: value for key, value in note.items() if key not in ("review_history", "undo_turns", "pending_review")}
    envelope["draft"] = {**public, "items": items, "stale": needs_update(note, digest),
                         "review_evidence": review_evidence}
    def compact(point):
        return {k: point[k] for k in ("id", "section", "text")} if point else None

    if "review_history" in note:
        envelope["draft"]["conversation"] = [
            {"doctor": turn["doctor"], "reply": turn["reply"], "undone": turn.get("undone", False),
             "changes": [{"before": compact(c["before"]), "after": compact(c["after"])} for c in turn["changes"]]}
            for turn in note["review_history"]]
        envelope["draft"]["can_undo"] = bool(note.get("undo_turns") and note["source_version"] == digest)
    if pending := note.get("pending_review"):
        envelope["draft"]["pending_review"] = {
            "id": pending["id"], "request": pending["request"],
            "changes": [{"before": compact(c["before"]), "after": compact(c["after"]),
                         "warning": c.get("warning", ""), "context": c.get("context", [])} for c in pending["changes"]]}
    if proposal := note.get("proposal"):
        envelope["draft"]["proposal"] = {**proposal, "point": point_view(proposal["point"], by_id)}
    return envelope


def saved_note(visit, provider=None):
    signed = visit / "signed-note.json"
    if signed.is_file():
        return read_json(signed)
    turns, digest = transcript_snapshot(visit)
    path = note_file(visit, provider)
    return view(read_json(path) if path.is_file() else None, turns, digest)


def doctor_statements(text):
    for sentence in sentences(text):
        remainder = DOCTOR_LEAD_IN.sub("", sentence).strip()
        if (remainder.strip(" .!?…") and not ACKNOWLEDGMENT.fullmatch(remainder) and not question(remainder)
                and not re.match(r"^(?:(?:would|should|could)\s+(?:we|you|I)|tell me|hello\b|hi\b)", remainder, re.I)):
            yield sentence


def match_text(text):
    return " ".join(text.strip(" \"“”‘’").casefold().split()).rstrip(".!")


def needs_question(text):
    words = text.strip().lower().split()
    return len(words) <= 6 and not re.search(r"\b(i|we|there)\b", text, re.I)


def history_dialogue(dialogue):
    # Keep question context for elliptical answers such as “Two weeks” or “No”.
    # A self-contained report can be summarized directly without the doctor's list of possibilities.
    selected = set()
    for pos, (_, role, words) in enumerate(dialogue):
        if role != "patient":
            continue
        selected.add(pos)
        if needs_question(words):
            previous = pos - 1
            while previous >= 0 and dialogue[previous][1] == "doctor":
                selected.add(previous)
                previous -= 1
    return [dialogue[pos] for pos in sorted(selected)]


def support_terms(text):
    # Match the adjective in a patient's report with its noun in a clinical summary.
    text = re.sub(r"\b([a-z]{3,})ness\b", r"\1", text, flags=re.I)
    short = set(re.findall(r"\b[a-z]{3}\b", text.lower())) - {
        "the", "and", "not", "can", "may", "any", "has", "had", "for", "was", "did", "got",
        "you", "how", "why", "her", "his", "its", "now", "but", "ago", "too", "two", "one", "yes"}
    return (content_terms(text) | short) - {"reason", "visit", "problem", "brief", "present", "complaint", "happen", "start"}


def check_history(text, cited, numbered):
    reports = [s for s in numbered.values() if s["speaker"] == "patient" and declarations(s["text"])]
    if not reports:
        return "", [], True
    report_words = {s["id"]: " ".join(declarations(s["text"])) for s in reports}
    report_terms = {key: support_terms(words) for key, words in report_words.items()}
    available = set().union(*report_terms.values())
    patient_words = " ".join(report_words.values())
    context = []
    for i, answer in numbered.items():
        if answer["id"] not in report_words or answer not in cited or not needs_question(answer["text"]):
            continue
        # A short reply can follow several consecutive questions from the doctor.
        # Only a single, unambiguous question can supply facts missing from the reply.
        prompts = []
        previous = i - 1
        while previous in numbered and numbered[previous]["speaker"] == "doctor":
            turn = numbered[previous]
            prompts.extend((turn, phrase) for phrase in sentences(turn["text"]) if asks_question(phrase))
            previous -= 1
        if len(prompts) == 1 and not re.search(r"\b(?:or|and)\b", prompts[0][1], re.I):
            context.append(prompts[0][0])
            available.update(support_terms(prompts[0][1]))
    questions = " ".join(phrase for s in numbered.values() for phrase in sentences(s["text"]) if asks_question(phrase))
    question_only = support_terms(questions) - available
    kept, used = [], set()
    omitted = False
    for sentence in sentences(text):
        terms = support_terms(sentence)
        uncertain = re.search(r"\b(unclear|ambiguous|unconfirmed|not clarified)\b", sentence, re.I)
        abrupt = r"\b(immediate(?:ly)?|instant(?:ly)?|sudden(?:ly)?|right away)\b"
        unconfirmed_timing = re.search(abrupt, sentence, re.I) and not re.search(abrupt, patient_words, re.I)
        if not terms.intersection(available) or (not uncertain and (terms.intersection(question_only) or unconfirmed_timing)):
            omitted = True
            continue
        # Restore missing citations only when the patient's words overlap the actual claim.
        quantities = amounts(sentence)
        refs = [s for s in reports if s in cited and
                (terms & report_terms[s["id"]] or quantities & amounts(report_words[s["id"]]))]
        needed = terms.intersection(available).difference(*(report_terms[s["id"]] for s in refs))
        candidates = sorted(reports, key=lambda s: s not in cited)
        while needed:
            best = max(candidates, key=lambda s: len(needed & report_terms[s["id"]]))
            overlap = needed & report_terms[best["id"]]
            if not overlap:
                break
            refs.append(best)
            needed -= overlap
        if context:
            refs.extend(s for s in cited if s["speaker"] == "patient" and needs_question(s["text"]))
        if not refs:
            omitted = True
            continue
        warnings = evidence_warnings(sentence, "reported", refs + context)
        if not uncertain and any("affirmed or denied" in warning or "number and its unit" in warning or
                                 "left or right" in warning for warning in warnings):
            omitted = True
            continue
        kept.append(sentence)
        used.update(s["id"] for s in refs + context)
    return " ".join(kept), [s for s in numbered.values() if s["id"] in used], omitted


def narrative_points(suggestions, numbered, transcript=None, review_sources=None):
    points = {}
    review_sections = set()
    for item in suggestions:
        if not set(item.sources) <= numbered.keys():
            raise InvalidDraft("A draft citation referred to an unavailable speaker turn.")
        sources = [numbered[i] for i in sorted(set(item.sources))]
        text = item.text.strip()
        if match_text(text) == "not documented":
            continue
        if item.section in ("reason", "history"):
            cited = sources
            text, sources, omitted = check_history(text, cited, transcript or numbered)
            if omitted:
                review_sections.add(item.section)
                if review_sources is not None:
                    ids = review_sources.setdefault(item.section, [])
                    for turn in cited:
                        if (turn["speaker"] == "patient" and turn["id"] not in ids and
                                any(support_terms(phrase) for phrase in declarations(turn["text"]))):
                            ids.append(turn["id"])
            if not text:
                continue
        else:
            statements = [(s, phrase) for s in sources if s["speaker"] == "doctor"
                          for phrase in doctor_statements(s["text"])]
            matched = [(s, phrase) for s, phrase in statements if match_text(phrase) == match_text(text)]
            if not matched:
                if statements:
                    review_sections.add(item.section)
                continue
            sources = [s for s, _ in matched]
            text = matched[0][1]
        identity = (item.section, match_text(text))
        if identity not in points:
            points[identity] = {"id": uuid4().hex, "section": item.section, "text": text, "source_ids": []}
        ids = points[identity]["source_ids"]
        ids.extend(s["id"] for s in sources if s["id"] not in ids)
    return list(points.values()), sorted(review_sections)


def supported_points(suggestions, numbered):
    seen = {}
    for item in suggestions:
        if not set(item.sources) <= numbered.keys():
            raise InvalidDraft("A draft citation referred to an unavailable speaker turn.")
        indices = {i for i in item.sources if not question(numbered[i]["text"])}
        for i in tuple(indices):
            previous = numbered.get(i - 1)
            if previous and previous["speaker"] != numbered[i]["speaker"] and question(previous["text"]):
                if i - 1 in item.sources or short_answer(numbered[i]["text"]):
                    indices.add(i - 1)
        sources = [numbered[i] for i in sorted(indices)]
        patient = any(s["speaker"] == "patient" and not question(s["text"]) for s in sources)
        clinician = any(s["speaker"] == "doctor" and not question(s["text"]) for s in sources)
        section = item.section
        if section == "findings" and patient and not clinician:
            section = "reported"
        if (section == "reported" and not patient) or (section in ("findings", "plan") and not clinician):
            continue
        warnings = evidence_warnings(item.text, section, sources)
        if section != item.section and re.search(r"\b(exam\w*|observed|measured)\b", item.text, re.I):
            warnings.append("This detail was reported by the patient. Check its wording against the source.")
        text = item.text
        if warnings:
            # Use the actual exchange when a concrete detail in the paraphrase lacks support.
            text = " ".join(f'{s["speaker"].capitalize()}: “{s["text"]}”' for s in sources)
        key = (section, " ".join(text.casefold().split()))
        ids = [s["id"] for s in sources]
        if key in seen:
            existing = seen[key]
            existing["source_ids"] = list(dict.fromkeys([*existing["source_ids"], *ids]))
            existing["generation_warnings"] = list(dict.fromkeys([*existing["generation_warnings"], *warnings]))
            continue
        seen[key] = {"id": uuid4().hex, "section": section, "text": text,
                     "source_ids": ids, "generation_warnings": warnings}
    return list(seen.values())


def cover_uncited_turns(model, items, numbered):
    # A model may summarize the complaint yet omit a subsequent reply. Check those turns
    # individually, and quote any recovered detail so its wording and negation are preserved.
    coverage = {}
    for item in items:
        for source in item["source_ids"]:
            slot = (source, "patient" if item["section"] == "reported" else "doctor")
            coverage.setdefault(slot, set()).update(content_terms(item["text"]))
    dialogue = [(i, s["speaker"], s["text"]) for i, s in numbered.items()]
    for index, turn in enumerate(dialogue):
        number, role, text = turn
        source = numbered[number]
        if question(text):
            continue
        covered = coverage.get((source["id"], role))
        if covered is not None:
            missing = [s for s in sentences(text) if content_terms(s) and not content_terms(s).intersection(covered)]
            if not missing:
                continue
            text = " ".join(missing)
            turn = (number, role, text)
        context = [row for row in dialogue[max(0, index - 2):index] if row[0] >= number - 2]
        section = model.classify(context, turn)
        if not section:
            continue
        refs = [{**source, "text": text}]
        previous = numbered.get(number - 1)
        if role == "patient" and previous and previous["speaker"] == "doctor" and question(previous["text"]):
            if short_answer(text):
                refs.insert(0, previous)
        quote = " ".join(f'{s["speaker"].capitalize()}: “{s["text"]}”' for s in refs)
        items.append({"id": uuid4().hex, "section": section, "text": quote,
                      "source_ids": [s["id"] for s in refs], "generation_warnings": []})
    order = {s["id"]: i for i, s in numbered.items()}
    return sorted(items, key=lambda point: min(order[i] for i in point["source_ids"]))


def generate_note(visit, provider=None, api_key=None):
    with note_lock(visit):
        require_unsigned(visit)
        turns, digest = transcript_snapshot(visit)
        path = note_file(visit, provider)
        previous = read_json(path) if path.is_file() else None
        if previous and (not needs_update(previous, digest) or previous["edited"] or previous.get("proposal") or previous.get("pending_review")
                         or (previous.get("review_history") and previous["source_version"] == digest)):
            return view(previous, turns, digest)
        numbered = {i: s for i, s in enumerate(turns, 1) if s["speaker"] in ("doctor", "patient") and s["text"].strip()}
        if not numbered:
            raise DraftConflict("This draft needs attributed speech. Check the speaker labels in the transcript first.")
        dialogue = [(i, s["speaker"], s["text"]) for i, s in numbered.items()]
        instructions = NARRATIVE_SYSTEM
        if provider and not any(phrase for _, role, words in dialogue if role == "doctor" for phrase in doctor_statements(words)):
            instructions = HISTORY_SYSTEM
            dialogue = history_dialogue(dialogue)
            if not dialogue:
                raise DraftConflict("This transcript has no attributed patient report or clinician statement to draft.")
        if provider:
            model_sources = {index: numbered[number] for index, (number, _, _) in enumerate(dialogue, 1)}
            dialogue = [(i, s["speaker"], s["text"]) for i, s in model_sources.items()]
        review_sources = {}
        if provider == "openai":
            items, review_sections = narrative_points(cloud_notes.suggest(dialogue, api_key, instructions=instructions),
                                                      model_sources, numbered, review_sources)
            model_name = cloud_notes.MODEL
        else:
            with model_lock:
                model = local_model()

                def draft_points():
                    if provider == "llama":
                        return narrative_points(model.suggest(dialogue, narrative=True, instructions=instructions),
                                                model_sources, numbered, review_sources)
                    suggestions = model.suggest(dialogue)
                    return cover_uncited_turns(model, supported_points(suggestions, numbered), numbered), []

                try:
                    items, review_sections = draft_points()
                except RuntimeError:
                    if getattr(model, "device", None) != "mps":
                        raise
                    model.use_cpu()
                    items, review_sections = draft_points()
                model_name = model.name
        with inference_lock:
            if transcript_snapshot(visit)[1] != digest:
                raise DraftConflict("The speaker labels changed during generation. Generate the draft again.")
            note = {"status": "draft", "revision": previous["revision"] + 1 if previous else 1,
                    "model": model_name, "source_version": digest, "edited": False, "items": items}
            if provider:
                note.update(provider=provider, format_version=NARRATIVE_VERSION, review_sections=review_sections)
                if review_sources:
                    note["review_sources"] = {section: ids for section, ids in review_sources.items() if ids}
            write_json(path, note)
        return view(note, turns, digest)


def edit_note(visit, revision, transcript_version, changes, provider=None):
    with note_lock(visit), inference_lock:
        path, note, turns, digest = checked_draft(visit, provider, revision, transcript_version)
        require_no_proposal(note)
        if not changes.keys() <= {point["id"] for point in note["items"]}:
            raise DraftConflict("An edited point no longer belongs to this draft. Reload the visit.")
        kept = []
        valid_sources = {s["id"] for s in turns}
        for point in note["items"]:
            if point["id"] in changes:
                text = changes[point["id"]].strip()
                if not text:
                    continue
                if text != point["text"]:
                    point.update(text=text, generation_warnings=[])
            if not set(point["source_ids"]) <= valid_sources:
                raise DraftConflict("A cited turn is missing. Remove the affected point before saving the reviewed draft.")
            kept.append(point)
        note.pop("undo_turns", None)
        note.update(source_version=digest, revision=revision + 1, edited=True, items=kept)
        return view(write_json(path, note), turns, digest)
