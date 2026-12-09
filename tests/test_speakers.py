import io
import json
import wave
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clinical_assistant import api, speech


def wav_bytes(pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setparams((pcm.shape[1], 2, speech.RATE, 0, "NONE", "not compressed"))
        file.writeframes(pcm.astype("<i2").tobytes())
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    with TestClient(api.app, base_url="http://127.0.0.1") as session:
        yield session


def test_roles_follow_their_channels_on_a_common_clock(client, monkeypatch, tmp_path, chart_id):
    rate = speech.RATE
    pcm = np.zeros((4 * rate, 2), dtype="<i2")
    # Patient starts first, the doctor's reply overlaps, then the patient speaks again.
    pcm[rate // 2:rate * 3 // 2, 1] = 3000
    pcm[rate:2 * rate, 0] = 6000
    pcm[3 * rate:rate * 7 // 2, 1] = 9000
    phrases = {3000: "Can I ask a question?", 6000: "Of course.", 9000: "My right knee hurts."}

    def recognize(samples, **options):
        words = []
        for value, text in phrases.items():
            active = np.flatnonzero(samples == value / 32768)
            if active.size:
                words.append({"start": active[0] / rate, "end": (active[-1] + 1) / rate, "word": " " + text})
        # ASR may combine both patient turns into one segment across the doctor's reply.
        return {"segments": [{"start": 0, "end": 4, "text": "".join(w["word"] for w in words), "words": words}]}

    monkeypatch.setattr(speech, "speech_model", lambda: SimpleNamespace(transcribe=recognize))
    visit = str(uuid4())
    url = f"/api/visits/{visit}"
    data = wav_bytes(pcm)
    headers = {"Content-Type": "audio/wav"}
    for _ in range(2):
        assert client.put(url + "/recording", params={"mode": "role_channels", "patient_id": chart_id},
                          content=data, headers=headers).status_code == 200
    assert client.put(url + "/recording", params={"patient_id": chart_id}, content=data, headers=headers).status_code == 409
    response = client.post(url + "/transcript")
    assert response.status_code == 200
    doc = response.json()
    assert doc["speaker_source"] == "role_channels"
    assert doc["capture_mode"] == "role_channels"
    turns = doc["segments"]
    assert [(s["speaker"], s["text"]) for s in turns] == [
        ("patient", phrases[3000]), ("doctor", phrases[6000]), ("patient", phrases[9000])
    ]
    assert [(s["start"], s["end"]) for s in turns] == [(0.5, 1.5), (1, 2), (3, 3.5)]
    assert len({s["id"] for s in turns}) == len(turns)
    assert client.post(url + "/transcript").json() == doc
    assert json.loads((tmp_path / visit / "transcript.json").read_text()) == doc


@pytest.mark.parametrize(("mode", "channels"), [("room", 2), ("role_channels", 1), ("role_channels", 2)])
def test_shared_and_duplicated_input_stays_unassigned(client, monkeypatch, mode, channels, chart_id):
    pcm = np.zeros((speech.RATE, channels), dtype="<i2")
    pcm[:, 0] = 4000
    if channels == 2:
        pcm[:, 1] = 2000 if mode == "role_channels" else 0
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: {
        "segments": [{"start": 0, "end": 1, "text": "Which knee?"}]
    })
    monkeypatch.setattr(speech, "speech_model", lambda: model)
    url = f"/api/visits/{uuid4()}"
    response = client.put(url + "/recording", params={"mode": mode, "patient_id": chart_id},
                          content=wav_bytes(pcm), headers={"Content-Type": "audio/wav"})
    assert response.status_code == 200
    doc = client.post(url + "/transcript").json()
    assert doc["speaker_source"] == "unknown"
    assert [turn["speaker"] for turn in doc["segments"]] == ["unknown"]


def test_reopen_legacy_transcript_without_running_asr_again(client, tmp_path):
    visit = str(uuid4())
    folder = tmp_path / visit
    folder.mkdir()
    (folder / "recording.wav").touch()
    legacy_turn = {"start": 1.2, "end": 2.8, "text": "Which knee?"}
    path = folder / "transcript.json"
    path.write_text(json.dumps({"visit_id": visit, "duration": 3, "segments": [legacy_turn]}))
    url = f"/api/visits/{visit}/transcript"
    doc = client.post(url).json()
    assert doc["segments"] == [{**legacy_turn, "id": f"{visit}-s0001", "speaker": "unknown"}]
    assert doc["capture_mode"] == "room"
    assert client.post(url).json() == doc == json.loads(path.read_text())


def test_slightly_early_word_alignment_preserves_negation():
    segment = {"words": [
        {"word": " No", "start": 0.6, "end": 0.8},
        {"word": " pain.", "start": 1.05, "end": 1.7},
    ]}
    assert list(speech.align_role_turns([segment], [(1.0, 2.0)])) == [
        {"start": 1.0, "end": 1.7, "text": " No pain."}
    ]


def test_silent_doctor_channel_produces_no_doctor_turn(client, monkeypatch, chart_id):
    pcm = np.zeros((speech.RATE, 2), dtype="<i2")
    pcm[:, 1] = 4000
    calls = []

    def transcribe(samples, **options):
        calls.append(len(samples))
        return {"segments": [{"start": 0, "end": 1, "text": "May I ask a question?"}]}

    monkeypatch.setattr(speech, "speech_model", lambda: SimpleNamespace(transcribe=transcribe))
    url = f"/api/visits/{uuid4()}"
    saved = client.put(url + "/recording", params={"mode": "role_channels", "patient_id": chart_id},
                       content=wav_bytes(pcm), headers={"Content-Type": "audio/wav"})
    assert saved.status_code == 200
    assert [turn["speaker"] for turn in client.post(url + "/transcript").json()["segments"]] == ["patient"]
    assert calls == [speech.RATE]
