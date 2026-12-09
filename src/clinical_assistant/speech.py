import io
import json
import subprocess
import sys
import wave
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import numpy as np
from numba import config as numba_config
import whisper

from . import diarization
from .room import VoiceTimeline, apply_roles, attach_voices


inference_lock = Lock()
RATE = whisper.audio.SAMPLE_RATE
# Whisper's CPU word alignment and the speaker frontend both use Numba. Its
# OpenMP runtime can crash inside a macOS web worker; inference here is serialized.
if sys.platform == "darwin" and numba_config.THREADING_LAYER == "default":
    numba_config.THREADING_LAYER = "workqueue"
if not numba_config.CACHE_DIR:
    numba_config.CACHE_DIR = str(Path(__file__).resolve().parents[2] / "local_data" / "cache" / "numba")


@lru_cache(maxsize=1)
def speech_model():
    return whisper.load_model("tiny", device="cpu")


def transcribe_feedback(recording):
    samples, _ = decode_recording(recording, "room")
    if not samples.size or np.max(np.abs(samples)) < 0.0005:
        raise ValueError("No speech was detected. Dictate again or type your feedback.")
    with inference_lock:
        result = speech_model().transcribe(samples, language="en", temperature=0, fp16=False,
                                           verbose=None, condition_on_previous_text=False)
    text = " ".join(s["text"].strip() for s in result["segments"] if s.get("no_speech_prob", 0) < .8).strip()
    if not text:
        raise ValueError("No speech was detected. Dictate again or type your feedback.")
    return text


def capture_mode(visit: Path) -> str:
    metadata = visit / "capture.json"
    return json.loads(metadata.read_text(encoding="utf-8"))["mode"] if metadata.is_file() else "room"


def decode_recording(recording: Path, mode: str):
    """Keep isolated channels or return the single track used for room diarization."""
    try:
        if mode == "room":
            return whisper.load_audio(str(recording)), False
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(recording), "-map", "0:a:0",
             "-ar", str(RATE), "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
            check=True, capture_output=True,
        )
        with wave.open(io.BytesIO(decoded.stdout), "rb") as wav:
            count = wav.getnchannels()
            raw = wav.readframes(wav.getnframes())
    except (RuntimeError, subprocess.CalledProcessError, wave.Error, EOFError) as error:
        raise ValueError("The saved recording could not be decoded. Start a new recording.") from error

    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, count).astype(np.float32) / 32768
    if count != 2:
        return samples.mean(axis=1), False
    # Some capture devices supply two copies of the same signal, sometimes at different gains.
    left, right = samples.T
    left_power, right_power = float(left @ left), float(right @ right)
    if left_power and right_power:
        similarity = abs(float(left @ right)) / (left_power * right_power) ** 0.5
        if similarity >= 0.995:
            return (left if left_power >= right_power else right), False
    return samples, True


def active_ranges(track):
    """Find audible intervals on an isolated channel, in seconds on the visit clock."""
    frame = RATE // 50
    peaks = np.maximum.reduceat(np.abs(track), np.arange(0, track.size, frame))
    active = np.flatnonzero(peaks > max(float(peaks.max()) * 0.002, 1 / 32768))
    if active.size:
        # Separate turns across 600 ms of quiet and retain 100 ms at either edge.
        for group in np.split(active, np.flatnonzero(np.diff(active) > 30) + 1):
            first = max(0, int(group[0] - 5) * frame)
            last = min(track.size, int(group[-1] + 6) * frame)
            yield first / RATE, last / RATE


def align_role_turns(segments, ranges):
    """Split an ASR segment that spans different turns on the same role channel."""
    midpoints = [(end + following) / 2 for (_, end), (following, _) in zip(ranges, ranges[1:])]
    for segment in segments:
        words = segment.get("words") or [{
            "start": segment["start"], "end": segment["end"], "word": segment["text"]
        }]
        groups = []
        previous_index = None
        previous_end = 0.0
        for word in words:
            index = bisect_right(midpoints, (word["start"] + word["end"]) / 2)
            if index != previous_index or word["start"] > previous_end + 0.8:
                groups.append((index, []))
            groups[-1][1].append(word)
            previous_index, previous_end = index, word["end"]
        for index, group in groups:
            lower, upper = ranges[index]
            start = max(lower, group[0]["start"])
            end = min(upper, group[-1]["end"])
            # Adjust timing on the whole phrase so a slightly early word such as "no" is retained.
            if end <= start:
                start, end = group[0]["start"], group[-1]["end"]
            yield {"start": start, "end": end, "text": "".join(word["word"] for word in group)}


def recognize(samples, speaker):
    duration = len(samples) / RATE
    known_role = speaker != "unknown"
    ranges = list(active_ranges(samples)) if known_role else [(0, duration)]
    if not ranges or not samples.any():
        return []
    result = speech_model().transcribe(
        np.ascontiguousarray(samples), language="en", fp16=False, temperature=0,
        verbose=None, word_timestamps=True,
    )
    turns = align_role_turns(result["segments"], ranges) if known_role else result["segments"]
    segments = []
    for segment in turns:
        start = round(min(duration, max(0, segment["start"])), 3)
        end = round(min(duration, max(start, segment["end"])), 3)
        text = segment["text"].strip()
        if text and end > start:
            turn = {"start": start, "end": end, "speaker": speaker, "text": text}
            if not known_role and segment.get("words"):
                turn["words"] = [
                    {"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3)}
                    for w in segment["words"]
                ]
            segments.append(turn)
    return segments


def write_json(path, document):
    with TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / path.name
        draft.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        draft.chmod(0o600)
        draft.replace(path)
    return document


def identify_segments(document):
    for number, segment in enumerate(document["segments"], 1):
        segment.setdefault("id", f"{document['visit_id']}-s{number:04d}")
        segment.setdefault("speaker", "unknown")
    return document


def doctor_reference_file(visit):
    return visit.parent / ".doctor-voice.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def with_reference_status(document, visit):
    if document.get("voice_review", {}).get("voices"):
        return {**document, "doctor_reference_saved": doctor_reference_file(visit).is_file()}
    return document


def saved_room_audio(recording):
    playback = recording.with_name("playback.wav")
    if playback.is_file():
        return decode_recording(playback, "room")[0]
    samples, separate = decode_recording(recording, capture_mode(recording.parent))
    return samples.mean(axis=1) if separate else samples


def match_saved_reference(document, samples, reference):
    review = document["voice_review"]
    doctor = diarization.match_doctor(samples, review["voices"], review["engine"], reference)
    review["reference_checked"] = reference["id"]
    if doctor:
        apply_roles(document, doctor, "matched")


def room_transcript(visit, samples, original, engine):
    try:
        voices, spans = diarization.analyze(samples, engine) if original["segments"] else ([], [])
    except (ImportError, OSError, RuntimeError):
        if engine == "acoustic-v1":
            raise
        engine = "acoustic-v1"
        voices, spans = diarization.analyze(samples, engine)
    timeline = VoiceTimeline(spans)
    segments = original["segments"]
    refreshed = []
    timing_retry = False
    if len(voices) >= 2 and any(
        not s.get("words") and s["speaker"] == "unknown" and timeline.mixed(s) for s in segments
    ):
        # Older shared-mic visits saved segment times. Recover word times only when a turn is mixed.
        try:
            refreshed = [w for s in recognize(samples, "unknown") for w in s.get("words", ())]
        except (OSError, RuntimeError):
            # Keep a readable older transcript available even if its ASR model is offline.
            timing_retry = True
    turns = attach_voices(segments, timeline, refreshed) if voices else [
        {k: v for k, v in segment.items() if k != "words"} for segment in segments
    ]
    document = {**original, "segments": turns, "speaker_source": "room_voices" if voices else "unknown"}
    document["voice_review"] = {"engine": engine, "voices": voices, "assignment": "pending", "doctor_voice": None}
    if timing_retry:
        document["voice_review"]["timing_retry"] = True
    profile = doctor_reference_file(visit)
    if profile.is_file() and len(voices) >= 2:
        match_saved_reference(document, samples, read_json(profile))
    return with_reference_status(write_json(visit / "transcript.json", document), visit)


def confirm_doctor(recording, voice_id, remember):
    visit = recording.parent
    with inference_lock:
        transcript = visit / "transcript.json"
        if not transcript.is_file():
            raise ValueError("Transcribe this visit before choosing the doctor's voice.")
        document = read_json(transcript)
        review = document.get("voice_review", {})
        voices = review.get("voices", [])
        voice = next((v for v in voices if v["id"] == voice_id), None)
        if not voice or len(voices) < 2:
            raise ValueError("Select one of the distinct voices detected in this visit.")
        if remember:
            engine = review["engine"]
            if engine == "resemblyzer-v1" and diarization.speaker_encoder() is None:
                raise ValueError("Install the speaker model used for this visit to remember its voice.")
            samples = saved_room_audio(recording)
            vector = diarization.voice_reference(samples, voice, engine)
            if vector is None:
                raise ValueError("This sample is too short to remember the voice. Confirm it for this visit only.")
            write_json(doctor_reference_file(visit), {"id": uuid4().hex, "engine": engine, "vector": vector.tolist()})
        apply_roles(document, voice_id, "confirmed")
        return with_reference_status(write_json(transcript, document), visit)


def forget_doctor(visits):
    with inference_lock:
        (visits / ".doctor-voice.json").unlink(missing_ok=True)


def transcribe_visit(recording: Path) -> dict:
    visit = recording.parent
    transcript = visit / "transcript.json"
    with inference_lock:
        source = visit / "room-source.json"
        if transcript.is_file() or source.is_file():
            document = read_json(transcript if transcript.is_file() else source)
            if document.get("speaker_source") == "role_channels":
                return document
            review = document.get("voice_review")
            if review and review["assignment"] != "pending":
                return with_reference_status(document, visit)
            if review and review["engine"] == diarization.engine_name() and not review.get("timing_retry"):
                profile = doctor_reference_file(visit)
                if len(review["voices"]) >= 2 and profile.is_file():
                    reference = read_json(profile)
                    if reference["engine"] == review["engine"] and reference["id"] != review.get("reference_checked"):
                        samples = saved_room_audio(recording)
                        match_saved_reference(document, samples, reference)
                        write_json(transcript, document)
                return with_reference_status(document, visit)
            if "speaker_source" not in document:
                document.update(capture_mode="room", speaker_source="unknown")
                write_json(transcript, identify_segments(document))
            if not recording.stat().st_size:
                return document
            try:
                samples = saved_room_audio(recording)
            except ValueError:
                return document
            original = read_json(source) if source.is_file() else write_json(source, document)
            return room_transcript(visit, samples, identify_segments(original), diarization.engine_name())

        mode = capture_mode(visit)
        samples, role_channels = decode_recording(recording, mode)
        if not samples.size:
            raise ValueError("The recording contains no audio samples. Start a new recording.")

        playback = samples.mean(axis=1) if role_channels else samples
        with TemporaryDirectory(dir=visit) as temporary:
            staging = Path(temporary)
            with wave.open(str(staging / "playback.wav"), "wb") as player:
                player.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                player.writeframes((playback * 32768).astype("<i2").tobytes())
            (staging / "playback.wav").replace(visit / "playback.wav")

        if role_channels:
            segments = []
            for speaker, track in zip(("doctor", "patient"), samples.T):
                segments.extend(recognize(track, speaker))
            segments.sort(key=lambda segment: segment["start"])
        else:
            segments = recognize(playback, "unknown")
        document = identify_segments({
            "visit_id": visit.name,
            "model": "tiny",
            "language": "en",
            "capture_mode": mode,
            "speaker_source": "role_channels" if role_channels else "unknown",
            "duration": round(len(playback) / RATE, 3),
            "segments": segments,
        })
        if role_channels:
            return write_json(transcript, document)
        write_json(visit / "room-source.json", document)
        return room_transcript(visit, playback, document, diarization.engine_name())
