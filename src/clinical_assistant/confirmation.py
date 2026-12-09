"""Source warnings and explicit clinician decisions for proposed note changes."""

import re
from itertools import groupby

from . import notes, review


def answer(message):
    """Recognize a complete answer. A qualification or a new fact must go through review."""
    if "?" in message:
        return None
    words = " ".join(re.sub(r"[^a-z0-9' ]+", " ", message.lower().replace("’", "'")).split())
    affirmative = (r"yes|yeah|yep|ok(?:ay)?|sure|correct|all right|sounds good|i agree|confirmed|confirm|accept|approve|"
                   r"i (?:confirm|approve|accept)(?: it| that)?|"
                   r"(?:that(?:'s| is)|it(?:'s| is)) (?:ok(?:ay)?|correct|right|fine)|"
                   r"i (?:did|(?:physically )?performed (?:it|the (?:exam(?:ination)?|test)))|"
                   r"(?:please )?(?:confirm|accept|approve|apply|add|use|do|go ahead with) "
                   r"(?:it|that|them|this|the (?:change|changes|proposed (?:wording|change|changes)))"
                   r"(?: to the (?:note|draft))?|(?:please )?go ahead")
    negative = (r"no|nope|cancel|discard|skip|never mind|(?:please )?(?:discard|cancel|skip|reject) "
                r"(?:it|that|them|the (?:change|changes|proposed (?:wording|change|changes)))|"
                r"(?:do not|don't) (?:add|apply|use) (?:it|that|them)|keep the (?:original|current wording)|"
                r"i (?:did not|didn't)(?: perform (?:it|the (?:exam(?:ination)?|test)))?")
    for action, phrase in (("confirm", affirmative), ("discard", negative)):
        if re.fullmatch(r"(?:" + phrase + r")(?: (?:and )?(?:" + phrase + r"))*(?: please)?", words):
            return action
    return None


def requested_statement(message):
    """A question about the chart alone supplies no clinical statement to endorse."""
    words = message.strip()
    if notes.asks_question(words) and not re.search(r"\b(?:can|could|would) you (?:please )?(?:add|put|document|change|move|record)\b", words, re.I):
        return False
    generic = set("please again the my this that it is was in section note finding entry assessment exam examination "
                  "plan reason history recheck check review wrong incorrect missing change fix correct update add "
                  "a an to of for visit problem".split())
    return bool(set(re.findall(r"[a-z0-9]+", words.lower())) - generic)


def topics(text):
    return notes.support_terms(notes.comparison_text(text)) - review.EDIT_WORDS - {
        "test", "check", "perform", "examin", "exam", "assess", "find", "normal", "same", "different",
        "feel", "felt", "result", "should", "would", "ask", "clinical", "physical", "physically", "imagin",
        "left", "right", "bilateral", "differ", "difference"}


def topic_overlap(terms, text):
    joined = re.sub(r"[^a-z]", "", text.lower())
    available = topics(text)
    return sum(word in available or (len(word) >= 6 and word in joined) for word in terms)


def exchanges(turns):
    """Keep the break between separate prompts while accommodating split ASR segments."""
    current = []
    for role, run in groupby(turns, lambda t: t["speaker"]):
        group = list(run)
        if role == "doctor":
            current = group
        elif role == "patient":
            yield current + group
            current = []
        else:
            if current:
                yield current
            current = []
    if current:
        yield current


def context_for(text, turns, cited):
    selected = {s["id"] for s in cited if s.get("id")}
    terms = topics(text)
    best = []
    score = 0
    for group in exchanges(turns):
        if any(s["id"] in selected and s["speaker"] == "doctor" for s in group):
            selected.update(s["id"] for s in group)
        elif any(s["id"] in selected for s in group):
            selected.update(s["id"] for s in group if s["speaker"] == "doctor" or review.reply_needs_prompt(s["text"]))
        overlap = topic_overlap(terms, " ".join(s["text"] for s in group))
        if overlap > score:
            best, score = group, overlap
    if best and not any(s["id"] in selected for s in best):
        selected.update(s["id"] for s in best)
    return [s for s in turns if s["id"] in selected]


def examination_warning(text, context):
    terms = topics(text)
    if not terms:
        return ""
    imagined = planned = False
    for group in exchanges(context):
        if not topic_overlap(terms, " ".join(s["text"] for s in group)):
            continue
        doctor = " ".join(s["text"] for s in group if s["speaker"] == "doctor")
        for clause in notes.sentences(doctor):
            if not topic_overlap(terms, clause):
                continue
            if re.search(r"\b(?:imagin\w*|hypothetical\w*)\b", clause, re.I):
                imagined = True
            elif review.PROPOSED_EXAM.search(clause):
                planned = True
            elif not notes.asks_question(clause) and re.search(
                    r"\b(?:tested|examined|measured|found|observed|intact|elicited|palpated|demonstrated)\b", clause, re.I):
                return ""
    if imagined:
        return "The recording describes an imagined exercise. Did you also perform the examination and confirm the proposed wording?"
    if planned:
        return "The recording describes a proposed examination. Did you perform it and can you confirm the proposed wording?"
    return ""


def conflicting_declaration(text, section, context):
    """Compare a clinician's newly dictated fact with same-topic, attributed visit statements."""
    role = "patient" if section in ("reason", "history") else "doctor"
    terms = topics(text)
    if not terms:
        return ""
    for row in context:
        if row["speaker"] != role:
            continue
        statements = notes.declarations(row["text"]) if role == "patient" else notes.doctor_statements(row["text"])
        for phrase in statements:
            if not topic_overlap(terms, phrase):
                continue
            proposed_side = set(notes.SIDE.findall(text.lower()))
            recorded_side = set(notes.SIDE.findall(phrase.lower()))
            if proposed_side and recorded_side and proposed_side.isdisjoint(recorded_side):
                return "The recorded side differs from your correction. Can you confirm the side in the proposed wording?"
            old = notes.amounts(phrase)
            for value, unit in notes.amounts(text):
                if any(u == unit for _, u in old) and (value, unit) not in old:
                    return "The recorded value differs from your correction. Can you confirm the proposed quantity?"
            warnings = notes.evidence_warnings(text, notes.evidence_section(section), [{**row, "text": phrase}])
            if any("affirmed or denied" in warning for warning in warnings):
                return "The recording and the proposed finding differ about what was present. Can you confirm this wording?"
    return ""
