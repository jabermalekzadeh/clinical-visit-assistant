# Doctor Assistant

Doctor Assistant is a clinical documentation project in early development. Its goal is to help a doctor draft a visit note from a conversation and find relevant information in the patient's chart during the appointment. The prototype uses fictional patients and simulated visits.

## Run the visit recorder

The recorder runs locally with Python 3.12, FFmpeg, and the English transcription mode of Whisper's multilingual `tiny` model. Install FFmpeg and the Python dependencies for a fresh environment (`python -m pip install -r requirements.txt`). Whisper downloads the model on first use if it is missing from its cache.

Start the server from the project directory.

```bash
python -m uvicorn clinical_assistant.api:app --app-dir src --reload --reload-dir src
```

Open [the visit recorder](http://127.0.0.1:8000). Choose a patient, or select **New patient**, enter a fictional name and select **Create patient**. Each chart has its own number, including when two patients share a name.

Click **Start recording**, allow microphone access, and speak. Click **Stop and transcribe** to save the audio and generate the text automatically. Each segment shows its start and end time. Click a timestamp to replay the words.

Keep the server running while you create and review notes. If the connection drops, run the same server command from the project directory and click **Reconnect to recorder** in the visit tab. The app checks for a saved draft first. If generation is still needed, click **Generate OpenAI draft** or **Generate Llama draft** using the saved transcript.

## Speaker labels

Use **Room microphone** for a two-person visit. After **Stop and transcribe**, the app analyzes the audio to group turns by voice. Play the samples under **Identify the doctor** and select the doctor's voice. When two voices are distinct, this choice labels their turns **Doctor** and **Patient** across the visit. The patient can speak first. Select a timestamp to check the assignment against the recording.

Select **Remember this doctor's voice on this computer** before choosing the doctor to save a local voice reference. Later recordings use it when one voice matches clearly. A close match between candidates prompts for confirmation. Use **Review speaker labels** to correct a visit or forget the saved reference. Overlapping speech, short replies, background noise and similar voices can cause missed turns or wrong groups. Unresolved words stay in the transcript. When more than two voices are detected, only the confirmed doctor receives a role.

The local speaker encoder, Resemblyzer, is included in `requirements.txt`. Existing installations can add it with `python -m pip install Resemblyzer==0.1.4` and restart the server. With the encoder unavailable, the recorder groups speech using local acoustic features. Voice references are specific to their encoder. Confirm and remember the doctor again after switching encoders.

Click **Try two-speaker example** to try the selected recording input with fictional speech. In room mode both voices are mixed onto one track before analysis. The example uses the Daniel and Samantha voices on macOS, or eSpeak NG on Linux. For an interface with separate microphones, select **Separate doctor and patient channels**, with the doctor on the left input and the patient on the right. A duplicated stereo signal uses the shared-microphone analysis.

## Saved visits

The app keeps the original recording, a seekable WAV copy, and `transcript.json` in `local_data/visits/<visit-id>/`. Room visits also keep the original transcription in `room-source.json`, so speaker review preserves the words. When a turn contains both voices, its first part keeps the original segment ID. Later parts link to that ID. A remembered doctor's voice reference is stored locally in `local_data/visits/.doctor-voice.json`. Git excludes the entire `local_data/` directory.

The visit's browser address reopens its saved transcript. Reopening an older shared-microphone visit analyzes the saved audio for speakers. If transcription fails after the audio is saved, **Retry** uses the same recording.

To run the tests, install `pytest` and `httpx`, then run `PYTHONPATH=src python -m pytest tests`.

## Draft a visit note

After transcription and speaker identification, choose a **Draft note model** and click **Generate Llama draft** or **Generate OpenAI draft**. Both models receive the same instructions and source turns. For a history-only conversation the input contains the patient's reports and the preceding questions needed for brief answers. The full transcript remains available for review. The draft summarizes the reason for the visit and the history. Examination, assessment and plan entries require a matching statement from the doctor. Empty sections display **Not documented.** Suggestions with unverifiable wording can prompt for transcript review.

On a new installation, set `DOCTOR_ASSISTANT_NOTE_MODEL` to a local Hugging Face model directory containing the safetensors weights and a tokenizer with a chat template. Alternatively, place the model or a link to it at `local_data/models/visit-note`. The prototype has been tested with Llama 2 7B Chat. The weights load on the first request. The app uses the Mac GPU when available and otherwise runs on CPU.

**OpenAI** uses GPT-6.2 Sol via the Responses API. Enter an API key in the local recorder when prompted, or supply `OPENAI_API_KEY` in the server environment. The initial draft-generation field clears its key on submission. Generating an OpenAI draft sends the attributed transcript text to OpenAI with response storage disabled. Audio, voice references, timestamps and visit identifiers stay local. Selecting a model or reopening its draft reads from local storage.

OpenAI requests use the recorder server’s configured HTTPS proxy and respect `NO_PROXY`. If a request fails, the recorder identifies DNS, certificate, proxy, timeout, or API authentication errors where possible. After restoring the connection, generate the note from the saved visit.

Expand **Sources** to read the cited words and play their timestamps. Unassigned turns are excluded. Review each draft for omissions, speaker attribution and unsupported details. Edit an entry directly or clear it to remove it, then click **Save draft edits**.

Switch the model to generate or reopen the other draft from the same recording. The visit folder stores them separately in `draft-note-llama.json` and `draft-note-openai.json`. Visits with a `draft-note.json` from the earlier recorder also offer **Earlier saved draft**. The app preserves each model's saved edits and flags changes to the transcript for review.

## Correct and sign a visit note

Open a draft and select **Dictate correction**. Describe one or more changes in your own words, then select **Stop and update note**. The app transcribes your feedback locally, updates the relevant sections, and highlights the revised entries. The latest exchange shows the affected sections and their previous wording. If the assistant needs clarification, answer using the same microphone. **Type feedback** provides the same conversation by keyboard.

Each follow-up uses the current draft and recent messages. For example, say “Move the Monday phone call to the plan,” then “Make that sentence shorter.” Expand **Sources** to hear the visit evidence. A new fact you explicitly confirm can be attributed to you as a **Clinician clarification**. **Undo last change** restores the wording before the last conversational edit.

When a proposed edit differs from the visit evidence, the review shows the exact wording, the reason for the warning and any related timestamped transcript. Say **“Yes, add it”** or click **Confirm and apply** to use that wording. You can also discard it or dictate a revision. The draft identifies disputed wording you approve as **Confirmed by the clinician during review** and keeps the original transcript as context. Final sign-off is a separate action.

The feedback recorder is separate from the visit recorder. Its temporary audio is deleted after transcription. Llama reviews feedback on this computer. When you select OpenAI, the app sends the review messages, current note and transcript evidence to OpenAI. A review key entered in the page is held only in that tab for the current review.

When the note reads correctly, enter the reviewer's name and select **Sign visit note**. This local sign-off records the name, time, reviewed revision and evidence in `signed-note.json`. Reopening the visit displays the signed, read-only version across both model selections.

## Patient history

Select **New visit** to prepare another appointment. The same patient stays selected, and you can choose a different chart before recording. **Signed visit history** lists the selected patient's signed notes by visit date, newest first. Select a dated entry to read the signed note in a separate tab while keeping the current appointment open.

To file a visit saved before patient charts were introduced, open its saved visit link, choose or create the correct patient and select **Link this visit**. The app preserves the original signature and wording. Patient IDs and visit associations are stored locally in `local_data/visits/patients.sqlite3`. The history reads the signed note from its original visit folder.

### Ask patient history

Select a patient and choose **Ask patient history**. Type a question and select **Search signed notes**. You can ask before recording, while the microphone is recording, or while reviewing the visit afterward. The search runs separately from the recorder.

For example, ask “When did the patient first mention tingling in the feet?” Each answer quotes the signed wording and links to the dated visit. A question about the first documented mention uses the earliest visit with supporting evidence. If the records do not answer the question, the app says so.

An open appointment uses only earlier signed visits from the selected chart. Once signed, the current note becomes a source for future visits. Llama checks passages locally. If the MiniLM sentence encoder (`sentence-transformers/all-MiniLM-L6-v2`) is already in the local model cache, the app uses it to rank passages by meaning. Selecting OpenAI and submitting a question sends the question and signed note passages from the selected chart to OpenAI. Questions and answers stay separate from the visit note and the patient profile.

## Pre-visit patient profile

Select a patient to see their latest approved profile above the visit history. The overview has six sections covering the summary, allergies, medications, physical exams, assessments, and plan and follow-up. Each entry links to its dated, signed visit note. An empty section displays **Not documented in this profile**.

Select **Generate profile draft** to build the first overview. Choose Llama for local processing or OpenAI to send the selected patient's signed note passages to that provider. The model selects relevant passages, and the draft uses the signed wording with its original timing. To try the other provider before reviewing a new draft, select **Change draft model**. Reading a saved profile requires no model call.

In **Review draft**, edit an entry, remove it, or add a missed passage from a signed note to the appropriate section. Use **Save draft edits** to come back later. To publish the reviewed version in the patient's local chart, enter the profile reviewer's name and select **Approve profile**. When another visit is signed, **Update profile draft** adds material from the new source to the reviewed entries. The approved version stays visible until the doctor approves its replacement.

## Planned features

- Show a before-and-after comparison of proposed profile changes at visit sign-off.
