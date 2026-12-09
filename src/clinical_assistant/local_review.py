"""Route short local-model review requests and write each edit from its own evidence."""

import json
import re
from string import ascii_uppercase

from . import confirmation, notes, review
from .note_model import CORRECTION_SYSTEM, InvalidDraft, ReviewChange, ReviewTurn


SECTIONS = {
    "reason": "reason for visit or main complaint",
    "history": "patient's history, symptoms, or answer to a question",
    "examination": "clinician's observed examination finding or measurement",
    "assessment": "clinician's stated impression or diagnosis",
    "plan": "clinician's proposed next step or follow-up",
}
ACTION = r"(?:please\s+)?(?:add|update|change|edit|revise|include|put|move|make|check|recheck|remove|delete|mention|document|clarify|record)\b"
SECTION_START = r"(?:in\s+|for\s+)?(?:the\s+)?(?:assessment|plan|history|examination|reason for (?:the )?visit)\b"
BOUNDARY = re.compile(r"(?:[.;]\s+|,\s*|\s+and\s+)(?:also\s+)?(?=" + ACTION + "|" + SECTION_START + r")", re.I)
REFERENCE = re.compile(r"\b(?:that|this) (?:sentence|entry|point|wording)|\b(?:make|reword|shorten|remove|delete|move|change) (?:that|it)\b", re.I)
REMOVE = re.compile(r"\b(remove|delete|omit|take out|strike)\b", re.I)


def choose(model, task, question, options):
    if len(options) == 1:
        return options[0][0]
    letters = dict(zip(ascii_uppercase, options))
    menu = "\n".join(f"{letter}. {text}" for letter, (_, text) in letters.items())
    messages = [{"role": "system", "content": task},
                {"role": "user", "content": question + "\n" + menu + "\nChoose one letter."}]
    return model.choose(messages, {letter: value for letter, (value, _) in letters.items()})


def lexical_score(words, text):
    return len((notes.support_terms(words) - review.EDIT_WORDS) & notes.support_terms(text))


def named_section(words):
    mentioned = re.findall(r"\b(reason|history|examination|exam|assessment|plan)\b", words, re.I)
    if not mentioned:
        return None
    name = mentioned[-1].lower()
    return "examination" if name == "exam" else name


def pending_entry(pending, words):
    if not pending:
        return None
    section = named_section(words)
    candidates = [p for p in pending["changes"] if not section or p["section"] == section]
    if len(candidates) > 1:
        scores = [confirmation.topic_overlap(confirmation.topics(p["text"]), words) for p in candidates]
        best = max(scores)
        if best and scores.count(best) == 1:
            return candidates[scores.index(best)]
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    if (section or REFERENCE.search(words) or
            re.match(r"^(?:yes|no|actually|only|instead|but|shorten|reword)\b", words, re.I) or
            confirmation.topic_overlap(confirmation.topics(candidate["text"]), words)):
        return candidate
    return None


def select_section(model, words, recent, prior, turns):
    explicit = named_section(words)
    if explicit:
        return explicit
    if len(recent) == 1 and REFERENCE.search(words):
        return recent[0]["section"]
    sample = sorted(turns, key=lambda t: -lexical_score(words, t[2]))[:5]
    question = (prior + "\nVisit excerpt:\n" + "\n".join(f"{role}: {line}" for _, role, line in sample)
                + "\nPhysician's request: " + words)
    return choose(model, "Which note section does the physician want to change? A patient's reported answer belongs in history.",
                  question, list(SECTIONS.items()) + [(None, "unclear which entry or section the physician means")])


def target_entry(model, section, words, entries, recent):
    if REFERENCE.search(words) and len(recent) == 1:
        return recent[0]
    moving = re.search(r"\b(move|reclassify|belongs)\b", words, re.I)
    candidates = [p for p in entries if moving or p["section"] == section]
    if not candidates:
        return None
    if len(candidates) == 1 and (section == "reason" or moving or REMOVE.search(words)):
        return candidates[0]
    candidates.sort(key=lambda p: -lexical_score(words, p["text"]))
    options = [(None, "Add a new detail about a different subject.")]
    options.extend((p, "Revise this entry: " + p["text"][:450]) for p in candidates[:20])
    return choose(model, "Select the existing entry about the requested subject, or choose to add a missing entry.",
                  "Physician's request: " + words, options)


def source_exchange(model, section, request, turns, target, refer_back):
    role = "patient" if section in ("reason", "history") else "doctor"
    options = []
    for pos, (n, speaker, text) in enumerate(turns):
        if speaker == "clinician clarification":
            if target and n in target["sources"]:
                options.append((n, text))
            continue
        if speaker != role:
            continue
        statements = notes.declarations(text) if role == "patient" else notes.doctor_statements(text)
        if section == "examination":
            statements = [s for s in statements if not review.PROPOSED_EXAM.search(s)]
        if section == "assessment":
            statements = [s for s in statements if not review.PROPOSED_EXAM.search(s)]
        if not any(statements):
            continue
        excerpt = text
        if role == "patient" and review.reply_needs_prompt(text):
            start = pos
            while start and turns[start - 1][1] == "doctor":
                start -= 1
            excerpt = " ".join(line for _, _, line in turns[start:pos + 1])
        options.append((n, excerpt))
    if not options:
        return []
    options.sort(key=lambda v: -lexical_score(request, v[1]))
    matching = [o for o in options if lexical_score(request, o[1])]
    candidates = matching or options
    prior_sources = set(target["sources"]) if target else set()
    if refer_back and prior_sources:
        return [t for t in turns if t[0] in prior_sources]
    selected = choose(model, "Select the passage that supports the exact requested detail. Choose insufficient evidence when no passage supports it.",
                      request, [(None, "Insufficient evidence")] + candidates[:12])
    if selected is None:
        return []
    pos = next(i for i, t in enumerate(turns) if t[0] == selected)
    picked = {selected} | prior_sources
    if turns[pos][1] == "patient" and review.reply_needs_prompt(turns[pos][2]):
        while pos and turns[pos - 1][1] == "doctor":
            pos -= 1
            picked.add(turns[pos][0])
    return [t for t in turns if t[0] in picked]


def declared_fact(words):
    # Only declarative clinician input can serve as new evidence. Exact wording is checked again on application.
    match = re.search(r"\b(?:I (?:confirm(?:ed)?|measured|observed|found|examined|diagnosed|prescribed|will|plan)|"
                      r"(?:add|document|include|record) that\b)\s+.+", words, re.I)
    if not match and re.match(r"^(?:(?:the|his|her|their|both|my|our)\s+).+\b(?:was|were|is|are|has|showed|measured)\b",
                              words, re.I) and not re.search(r"\b(?:note|draft|section|entry|wrong|incorrect)\b", words, re.I):
        match = re.fullmatch(r".+", words)
    if not match or notes.asks_question(words) or re.search(r"\b(if|whether)\b", match[0], re.I):
        return ""
    return re.sub(r"^(?:(?:add|document|include|record) that|I confirm that)\s+", "", match[0], flags=re.I)


def write_change(model, words, section, target, evidence, fact):
    sources = list(evidence)
    if fact:
        sources.append((0, "clinician clarification", fact))
    if not sources:
        raise InvalidDraft(f"What specific detail should I document in the {section} section?")
    current = target["text"] if target else ""
    shorten = bool(current and re.search(r"\b(shorter|shorten|concise|brief)\b", words, re.I))
    payload = {"section": section, "current_entry": current, "instruction": words}
    numbered = [(i, role, text) for i, (_, role, text) in enumerate(sources, 1)]
    instructions = CORRECTION_SYSTEM
    if shorten:
        instructions += f" Give the replacement in at most {max(2, len(current.split()) - 2)} words."
    try:
        suggestions = model.suggest(numbered, narrative=True, instructions=instructions, review=payload)
    except InvalidDraft:
        suggestions = []
    items = [p for p in suggestions if p.section == section and p.sources and all(0 < n <= len(sources) for n in p.sources)]
    if len(items) == 1:
        item = items[0]
        used = [sources[i - 1][0] for i in item.sources]
        text = item.text
    elif len(sources) == 1 and (not target or set(target["sources"]) <= {sources[0][0]}):
        n, role, statement = sources[0]
        used = [n]
        attribution = "The patient reported" if role == "patient" else "The clinician stated"
        text = f'{attribution}, “{statement}”'
    else:
        raise InvalidDraft(f"How would you like the {section} entry to read?")
    if shorten and len(text) >= len(current):
        if len(sources) == 1 and set(target["sources"]) == {sources[0][0]}:
            n, role, statement = sources[0]
            shorter = f'“{statement}”'
            future = re.fullmatch(r"(?:I|we)(?: will|['’]ll)\s+([^.!?]+)[.!]?", statement, re.I)
            if role == "doctor" and section == "plan" and future:
                action = re.sub(r"\byou\b", "the patient", future[1], flags=re.I)
                shorter = action[:1].upper() + action[1:] + "."
            if len(shorter) < len(current):
                text, used = shorter, [n]
        if len(text) >= len(current):
            raise InvalidDraft("What wording can I shorten while keeping the details you want?")
    return ReviewChange(entry=target["entry"] if target else 0, section=section, text=text,
                        sources=[n for n in used if n], fact=fact)


def requested_change(model, words, section, target, context, warning, fact, previous=""):
    """Prepare exact wording to show a reviewer when the recording cannot establish it."""
    text = "" if previous else fact
    if not text:
        instructions = """Copyedit the physician's requested wording into one short clinical note entry.
Use only the clinical details the physician explicitly asks to record. Preserve the result as reported
by the patient when applicable. Do not infer normality, diagnoses, laterality or numbers.
This wording will be shown to the clinician for confirmation. If the physician asks an open question
or supplies no finding or action to document, return an empty text. Return JSON with one string field, text."""
        payload = {"section": section, "current_entry": target["text"] if target else "", "request": words}
        if previous:
            instructions = """Edit the existing clinical sentence supplied in previous_proposal.
Start from its original wording. Make only the requested change. Keep the patient's reported outcome
and other details, unless the physician explicitly asks to change them. For a side correction,
insert or replace the side in the original sentence. Omit conversational acknowledgments.
Return the complete revised note sentence as JSON with one string field, text."""
            payload = {"section": section, "previous_proposal": previous, "request": words}
        prompt = model.prompt([], instructions=instructions, review=payload)
        if len(prompt) + 230 <= model.context:
            raw = model.complete(prompt, '{"text":', 200)
            try:
                record, _ = json.JSONDecoder().raw_decode(raw)
                text = record.get("text", "") if isinstance(record, dict) else ""
            except ValueError:
                pass
    if not isinstance(text, str) or not text.strip() or not confirmation.topic_overlap(confirmation.topics(words + " " + previous), text):
        raise InvalidDraft(f"What specific wording should I propose for the {section} section?")
    if set(notes.SIDE.findall(words.lower())) - set(notes.SIDE.findall(text.lower())):
        raise InvalidDraft("What exact wording should I use for the side you specified?")
    return ReviewChange(entry=target["entry"] if target else 0, section=section, text=text,
                        sources=[s["id"] for s in context], fact="", source_warning=warning)


def review_turn(model, turns, context):
    entries = context["entries"]
    recent = [p for p in entries if p["entry"] in context["last_changed_entries"]]
    history = context["conversation"]
    prior = ""
    if history:
        last = history[-1]
        prior = "Previous request: " + last["doctor"] + "\nAssistant: " + last["assistant"]
    pending = context.get("pending_proposal")
    if pending:
        prior = "Unconfirmed proposal: " + json.dumps(pending, ensure_ascii=False)
    transcript = [{"id": n, "speaker": who, "text": text} for n, who, text in turns if who in ("doctor", "patient")]
    changes = []
    try:
        for words in BOUNDARY.split(context["latest_message"]):
            words = words.strip()
            if not words:
                continue
            prior_edit = pending_entry(pending, words)
            if not prior_edit and re.fullmatch(r"(?:please\s+)?(?:make (?:it|that|this)(?: sentence| entry)? (?:clearer|shorter)|"
                            r"(?:check|recheck|revise|change|rewrite|shorten)(?: it| that| this)?(?: again)?)[.!? ]*",
                            words, re.I) and len(recent) != 1 and len(entries) != 1:
                raise InvalidDraft("Which sentence would you like me to change?")
            if (not prior_edit and REFERENCE.search(words) and not recent and not lexical_score(words, " ".join(p["text"] for p in entries))
                    and not any(re.search(r"\b" + name + r"\b", words, re.I) for name in SECTIONS)):
                raise InvalidDraft("Which sentence would you like me to change?")
            section = prior_edit["section"] if prior_edit else select_section(model, words, recent, prior, turns)
            if not section:
                raise InvalidDraft("Which part of the note would you like me to change?")
            target = (next((p for p in entries if p["entry"] == prior_edit["entry"]), None) if prior_edit
                      else target_entry(model, section, words, entries, recent))
            if REMOVE.search(words):
                if not target:
                    raise InvalidDraft("Which existing sentence should I remove?")
                changes.append(ReviewChange(entry=target["entry"], section=section, text="", sources=[], fact=""))
                continue
            followup = bool(REFERENCE.search(words) and target)
            fact = declared_fact(words)
            request = words
            if pending or (history and not history[-1]["entries"] and "?" in history[-1]["assistant"]):
                request = prior + "\nDoctor's answer: " + words
            relevant = confirmation.context_for(request, transcript, [])
            previous = prior_edit["text"] if prior_edit else ""
            warning = confirmation.examination_warning(words + " " + previous, relevant) if section == "examination" else ""
            if not warning and fact:
                warning = confirmation.conflicting_declaration(fact, section, relevant)
            if not warning and prior_edit:
                warning = prior_edit["warning"]
            if warning and confirmation.requested_statement(words):
                changes.append(requested_change(model, words, section, target, relevant, warning, fact, previous))
                continue
            evidence = source_exchange(model, section, request, turns, target, followup)
            if not evidence and not fact and confirmation.requested_statement(words):
                changes.append(requested_change(model, words, section, target, relevant,
                               "The visit does not document this wording. Can you confirm it from your own knowledge?", fact))
            else:
                changes.append(write_change(model, request, section, target, evidence, fact))
    except InvalidDraft as error:
        return ReviewTurn(changes=[], reply=str(error))
    return ReviewTurn(changes=changes, reply="")
