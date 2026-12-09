"""Attach visit-local voice groups to the original words, then apply confirmed roles."""

import re
from bisect import bisect_right
from collections import Counter
from difflib import SequenceMatcher


class VoiceTimeline:
    def __init__(self, spans):
        self.spans = spans
        self.ends = [end for _, end, _ in spans]

    def coverage(self, start, end):
        amounts = Counter()
        i = bisect_right(self.ends, start)
        while i < len(self.spans) and self.spans[i][0] < end:
            left, right, voice = self.spans[i]
            amounts[voice] += min(end, right) - max(start, left)
            i += 1
        return amounts

    def voice(self, start, end):
        # Some ASR word boundaries coincide. Use a short neighborhood in that case.
        if end - start < .08:
            mid = (start + end) / 2
            start, end = mid - .04, mid + .04
        coverage = self.coverage(start, end)
        if not coverage:
            return None
        voice, best = coverage.most_common(1)[0]
        if best < .32 * (end - start) or best < .68 * sum(coverage.values()):
            return None
        return voice

    def mixed(self, segment):
        ranked = self.coverage(segment["start"], segment["end"]).most_common(2)
        return len(ranked) == 2 and ranked[1][1] > .18


def original_word_times(text, recognized):
    """Map times back to the exact original words; a second ASR pass cannot change the text."""
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return []
    timed = []
    for word in recognized:
        parts = word["word"].split()
        for i, part in enumerate(parts):
            step = (word["end"] - word["start"]) / len(parts)
            timed.append((part, word["start"] + i * step, word["start"] + (i + 1) * step))
    normalize = lambda token: "".join(c for c in token.casefold() if c.isalnum())
    matcher = SequenceMatcher(None, [normalize(w) for w in tokens], [normalize(w[0]) for w in timed], autojunk=False)
    result = [None] * len(tokens)
    for original, recognized_index, count in matcher.get_matching_blocks():
        for i in range(count):
            result[original + i] = timed[recognized_index + i][1:]
    return list(zip(tokens, result))


def attach_voices(segments, timeline, refreshed_words=()):
    turns = []
    refreshed_ends = [word["end"] for word in refreshed_words]
    for segment in segments:
        base = {key: value for key, value in segment.items() if key != "words"}
        start, end = base["start"], base["end"]
        if base["speaker"] != "unknown":
            turns.append(base)
            continue
        mixed = timeline.mixed(base)
        if not mixed and (voice := timeline.voice(start, end)):
            turns.append({**base, "voice_id": voice})
            continue
        words = segment.get("words", [])
        if not words and mixed:
            index = bisect_right(refreshed_ends, start - .15)
            words = []
            while index < len(refreshed_words) and refreshed_words[index]["start"] < end + .15:
                words.append(refreshed_words[index])
                index += 1
        if not words:
            turns.append({**base, "voice_id": None})
            continue
        groups = []
        for token, bounds in original_word_times(base["text"], words):
            voice = timeline.voice(*bounds) if bounds is not None else None
            if not groups or groups[-1][0] != voice:
                groups.append((voice, []))
            groups[-1][1].append((token, bounds))
        if len(groups) <= 1:
            turns.append({**base, "voice_id": groups[0][0] if groups else None})
            continue
        # Share the same boundary between neighboring turns. Unmatched text stays visible.
        boundaries = [start]
        for (_, left), (_, right) in zip(groups, groups[1:]):
            before, after = left[-1][1], right[0][1]
            if before and after:
                boundary = (before[1] + after[0]) / 2
            else:
                boundary = before[1] if before else after[0]
            boundaries.append(max(boundaries[-1], min(end, boundary)))
        boundaries.append(end)
        for i, (voice, group) in enumerate(groups):
            turns.append({
                **base, "id": base["id"] if i == 0 else f"{base['id']}-t{i + 1:02d}",
                "parent_id": base["id"], "voice_id": voice,
                "start": round(boundaries[i], 3), "end": round(boundaries[i + 1], 3),
                "text": " ".join(token for token, _ in group),
            })
    return turns


def apply_roles(document, doctor, assignment):
    review = document["voice_review"]
    review.update(doctor_voice=doctor, assignment=assignment)
    for segment in document["segments"]:
        voice = segment.get("voice_id")
        if voice:
            segment["speaker"] = "unknown"
            if doctor and voice == doctor:
                segment["speaker"] = "doctor"
            elif doctor and len(review["voices"]) == 2:
                segment["speaker"] = "patient"
    return document
