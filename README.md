# Doctor Assistant

Doctor Assistant is a clinical documentation project in early development. Its goal is to help a doctor draft a visit note from a conversation and find relevant information in the patient's chart during the appointment. The prototype uses fictional patients and simulated visits.

## Run the visit recorder

The recorder runs locally with Python 3.12, FFmpeg, and the English transcription mode of Whisper's multilingual `tiny` model. Install FFmpeg and the Python dependencies for a fresh environment (`python -m pip install -r requirements.txt`). Whisper downloads the model on first use if it is missing from its cache.

Start the server from the project directory.

```bash
python -m uvicorn clinical_assistant.api:app --app-dir src
```

Open [the visit recorder](http://127.0.0.1:8000). Click **Start recording**, allow microphone access, and speak. Click **Stop and transcribe** to save the audio and generate the text automatically. Each segment shows its start and end time. Click a timestamp to replay the words.

The app keeps the original recording, a seekable WAV copy, and `transcript.json` in `local_data/visits/<visit-id>/`. This directory is excluded from Git. The visit's browser address reopens its saved transcript. If transcription fails after the audio is saved, **Retry** uses the same recording.

To run the save-and-retry test, install `pytest` and `httpx`, then run `PYTHONPATH=src python -m pytest tests`.

## Planned features

- Label each speaker so the doctor can distinguish a patient's account from a clinician's question or observation.
- Generate an editable visit note with links to the supporting transcript segments and audio.
- Answer questions about the selected patient's history with dated passages from earlier records.
- Let the doctor sign the visit note and separately approve changes to the patient's ongoing profile.
