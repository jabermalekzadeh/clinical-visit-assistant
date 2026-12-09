import io
import json
import wave
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from clinical_assistant import api


def test_saved_recording_survives_a_failed_transcription(tmp_path, monkeypatch, chart_id):
    monkeypatch.setattr(api, "VISITS", tmp_path)
    sample = io.BytesIO()
    with wave.open(sample, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(32000))
    data = sample.getvalue()
    visit = str(uuid4())
    url = f"/api/visits/{visit}"
    headers = {"Content-Type": "audio/wav"}
    recording = url + "/recording?patient_id=" + chart_id

    with TestClient(api.app, base_url="http://127.0.0.1") as client:
        assert client.put(recording, content=data, headers=headers).status_code == 200
        with patch.object(api, "transcribe_visit", side_effect=RuntimeError("model unavailable")):
            assert client.post(url + "/transcript").status_code == 503
        assert client.get(url + "/audio").content == data
        assert not (tmp_path / visit / "transcript.json").exists()

        assert client.put(recording, content=data, headers=headers).status_code == 200
        assert client.put(recording, content=b"different", headers=headers).status_code == 409
        response = client.post(url + "/transcript")
        assert response.status_code == 200
        saved = json.loads((tmp_path / visit / "transcript.json").read_text())
        assert response.json() == saved
        assert saved["segments"] == [] and saved["duration"] == 1
        assert client.post(url + "/transcript").json() == saved
