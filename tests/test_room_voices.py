import io
import json
import shutil
import sys
import wave
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, diarization, speech
from clinical_assistant.example import speaker_example
from clinical_assistant.room import VoiceTimeline, apply_roles, attach_voices


def mono_visit(pitches):
    """Make distinct harmonic voices with syllables and one shared audio channel."""
    pieces, words = [], []
    for i, pitch in enumerate(pitches):
        t = np.arange(2 * speech.RATE) / speech.RATE
        phase = 2 * np.pi * np.cumsum(pitch * (1 + .035 * np.sin(5 * t + i))) / speech.RATE
        envelope = .3 + .7 * np.sin(2 * np.pi * 2.2 * t) ** 2
        voice = sum(np.sin(h * phase) / h for h in range(1, 16))
        pieces.extend(((voice * envelope * 4500).astype("<i2"), np.zeros(speech.RATE // 2, "<i2")))
        words.append({"word": (" Which knee?", " My left knee.", " Since yesterday.")[i],
                      "start": 2.5 * i + .10, "end": 2.5 * i + 1.90})
    data = io.BytesIO()
    with wave.open(data, "wb") as target:
        target.setparams((1, 2, speech.RATE, 0, "NONE", "not compressed"))
        target.writeframes(np.concatenate(pieces).tobytes())
    return data.getvalue(), {"segments": [
        {"start": .1, "end": words[-1]["end"], "text": "".join(w["word"] for w in words),
         "words": words}
    ]}


@pytest.fixture
def shared(tmp_path, monkeypatch, chart_id):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    monkeypatch.setattr(diarization, "speaker_encoder", lambda: None)
    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        def upload(pitches):
            audio, recognition = mono_visit(pitches)
            monkeypatch.setattr(speech, "speech_model", lambda: SimpleNamespace(
                transcribe=lambda *args, **kwargs: recognition
            ))
            url = f"/api/visits/{uuid4()}"
            client.put(url + "/recording", params={"patient_id": chart_id}, content=audio,
                       headers={"content-type": "audio/wav"}).raise_for_status()
            return url
        yield client, upload


def test_shared_microphone_enrollment_and_reversed_order(shared, tmp_path):
    client, upload = shared
    url = upload([223, 112, 223])
    first = client.post(url + "/transcript").json()
    assert first["speaker_source"] == "room_voices"
    assert [(s["voice_id"], s["speaker"]) for s in first["segments"]] == [
        ("voice_1", "unknown"), ("voice_2", "unknown"), ("voice_1", "unknown")
    ]
    assert not first["doctor_reference_saved"]
    assert client.put(url + "/doctor-voice", json={"voice_id": "voice_9"}).status_code == 422
    response = client.put(url + "/doctor-voice", json={"voice_id": "voice_2", "remember": True})
    response.raise_for_status()
    confirmed = response.json()
    assert confirmed["doctor_reference_saved"]
    assert [s["speaker"] for s in confirmed["segments"]] == ["patient", "doctor", "patient"]
    assert client.post(url + "/transcript").json() == confirmed
    assert [s["id"] for s in first["segments"]] == [s["id"] for s in confirmed["segments"]]
    profile = tmp_path / ".doctor-voice.json"
    assert "vector" in json.loads(profile.read_text())
    assert profile.stat().st_mode & 0o077 == 0
    assert "vector" not in response.text

    next_url = upload([114, 220, 114])
    new = client.post(next_url + "/transcript").json()
    assert new["voice_review"]["assignment"] == "matched"
    assert [s["speaker"] for s in new["segments"]] == ["doctor", "patient", "doctor"]
    corrected = client.put(next_url + "/doctor-voice", json={"voice_id": "voice_2"}).json()
    assert [s["speaker"] for s in corrected["segments"]] == ["patient", "doctor", "patient"]
    assert client.delete("/api/doctor-voice").status_code == 204
    assert not profile.exists()
    assert client.post(url + "/transcript").json()["segments"] == confirmed["segments"]
    later = client.post(upload([114, 220, 114]) + "/transcript").json()
    assert later["voice_review"]["assignment"] == "pending"


def test_one_consistent_voice_stays_unconfirmed(shared):
    client, upload = shared
    url = upload([147, 147, 147])
    doc = client.post(url + "/transcript").json()
    assert len(doc["voice_review"]["voices"]) == 1
    assert all(s["speaker"] == "unknown" for s in doc["segments"])
    assert client.put(url + "/doctor-voice", json={"voice_id": "voice_1"}).status_code == 422


def test_remembered_doctor_also_matches_a_previously_unconfirmed_visit(shared):
    client, upload = shared
    older = upload([114, 220, 114])
    assert client.post(older + "/transcript").json()["voice_review"]["assignment"] == "pending"
    recent = upload([223, 112, 223])
    client.post(recent + "/transcript").raise_for_status()
    client.put(recent + "/doctor-voice", json={"voice_id": "voice_2", "remember": True}).raise_for_status()
    assert client.post(older + "/transcript").json()["voice_review"]["doctor_voice"] == "voice_1"


def test_existing_room_visit_keeps_original_words_and_ids(shared, tmp_path):
    client, upload = shared
    url = upload([223, 112, 223])
    visit = url.split("/")[-1]
    original = {
        "visit_id": visit, "duration": 7.5, "capture_mode": "room", "speaker_source": "unknown",
        "segments": [{"id": "reviewed-segment", "speaker": "unknown", "start": .1, "end": 6.9,
                      "text": "Which knee? My left knee. Not since yesterday."}]
    }
    path = tmp_path / visit
    (path / "transcript.json").write_text(json.dumps(original))
    doc = client.post(url + "/transcript").json()
    assert len(doc["voice_review"]["voices"]) == 2
    assert json.loads((path / "room-source.json").read_text()) == original
    assert " ".join(s["text"] for s in doc["segments"]) == original["segments"][0]["text"]
    assert doc["segments"][0]["id"] == "reviewed-segment"
    assert all(s["parent_id"] == "reviewed-segment" for s in doc["segments"])
    assert any("Not" in s["text"] and not s["voice_id"] for s in doc["segments"])
    assert client.post(url + "/transcript").json() == doc


def test_ambiguous_audio_and_extra_participant_keep_their_words():
    timeline = VoiceTimeline([(0, .4, "voice_1"), (.6, 1, "voice_2")])
    turns = attach_voices([{"id": "s1", "start": 0, "end": 1, "speaker": "unknown", "text": "No fever."}], timeline)
    assert turns[0]["text"] == "No fever." and turns[0]["voice_id"] is None
    doc = {"voice_review": {"voices": [{"id": f"voice_{i}"} for i in (1, 2, 3)]},
           "segments": [{"voice_id": f"voice_{i}", "speaker": "unknown"} for i in (1, 2, 3)]}
    apply_roles(doc, "voice_2", "confirmed")
    assert [s["speaker"] for s in doc["segments"]] == ["unknown", "doctor", "unknown"]


def test_neural_reference_requires_a_clear_match_from_the_same_engine(monkeypatch):
    vectors = [np.array([.95, .05]), np.array([.05, .96])]
    monkeypatch.setattr(diarization, "voice_reference", lambda _, voice, engine: vectors[voice["index"]])
    voices = [{"index": 0, "id": "voice_1"}, {"index": 1, "id": "voice_2"}]
    profile = {"engine": "resemblyzer-v1", "vector": [1., 0.]}
    assert diarization.match_doctor(None, voices, "resemblyzer-v1", profile) == "voice_1"
    assert diarization.match_doctor(None, voices, "acoustic-v1", profile) is None
    vectors[1] = np.array([.96, .07])
    assert diarization.match_doctor(None, voices, "resemblyzer-v1", profile) is None


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("say"), reason="uses macOS speech voices")
def test_pretrained_model_groups_spoken_example_after_mixing_to_mono():
    if diarization.speaker_encoder() is None:
        pytest.skip("pretrained speaker encoder unavailable")
    with wave.open(io.BytesIO(speaker_example()), "rb") as file:
        stereo = np.frombuffer(file.readframes(file.getnframes()), "<i2").reshape(-1, 2).astype(np.float32) / 32768
    voices, spans = diarization.analyze(stereo.mean(axis=1), "resemblyzer-v1")
    assert len(voices) == 2
    timeline = VoiceTimeline(spans)
    doctor_turns = list(speech.active_ranges(stereo[:, 0]))
    patient_turns = list(speech.active_ranges(stereo[:, 1]))
    assert [timeline.voice(a, b) for a, b in doctor_turns] == ["voice_2"]
    assert [timeline.voice(a, b) for a, b in patient_turns] == ["voice_1", "voice_1"]
