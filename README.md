# Clinical Visit Assistant

[![Try Live Demo](docs/try-live-demo.svg)](https://clinical-visit-assistant.stripymouse33.chatgpt.site)

Explore two fictional visits in your browser without signing in or installing anything. The demo uses synthetic audio and precomputed Whisper and Llama outputs.

Clinical Visit Assistant turns a recorded conversation into a structured note that a clinician can review against the original audio. At the next appointment, the clinician can ask a question about earlier visits and open the signed note behind the answer.

The app runs locally with Python, FastAPI, SQLite and Whisper. Choose local Llama or OpenAI for text processing.

**Use fictional patients and simulated conversations only.** This prototype requires human review. It has no user authentication or clinical validation.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Visit workflow](#visit-workflow) · [Data handling](#data-handling) · [Tests and limitations](#tests-and-limitations)

## One example across two visits

The [built-in example](src/clinical_assistant/example.py) starts with a short conversation about knee pain. The patient describes the problem in one sentence.

> My right knee has been aching for three weeks.

| Stage | What the clinician can check |
| --- | --- |
| Transcript | Select the patient's timestamp to replay the sentence and verify the speaker. |
| Reviewed visit note | The reason for the visit is right knee pain. The history records a duration of three weeks. |
| Missing information | The conversation gives no examination finding, assessment or plan. The expected wording in these sections is **Not documented**. |
| Next appointment | Ask “Which knee was aching?” and open the dated source to verify the answer against the signed note. |

The clinician can search **while recording continues**. The search uses a typed question and earlier signed notes from the selected chart. Transcription starts when recording stops.

## Quick start

Install Python 3.12 and FFmpeg. Check that `ffmpeg -version` works in your terminal. From the project directory on macOS or Linux, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn clinical_assistant.api:app --app-dir src --reload --reload-dir src
```

Open [the local recorder](http://127.0.0.1:8000). Whisper downloads the multilingual `tiny` model on first use if it is missing from the local cache.

1. Select **New patient**, enter a fictional name and select **Create patient**.
2. Select **Separate doctor and patient channels** and click **Try two-speaker example**. This uses synthetic speech and requires no microphone or text model. The example uses Daniel and Samantha on macOS, or eSpeak NG on Linux.
3. Replay each timestamp. To test voice grouping, start a new visit and repeat the example with **Room microphone** selected.

### Choose a text model

Drafting, conversational corrections, profile generation and history questions need a text model. Each task offers a local or cloud option.

| Provider | Configuration |
| --- | --- |
| Local Llama | Set `DOCTOR_ASSISTANT_NOTE_MODEL` to a local model directory before starting the server, or place the model or a symlink at `local_data/models/visit-note`. The loader expects safetensors weights and a tokenizer with a chat template. Tested with Llama 2 7B Chat. |
| OpenAI | Enter a key when prompted or set `OPENAI_API_KEY` in the server environment. The [Responses API adapter](src/clinical_assistant/cloud_notes.py) specifies `gpt-6.2-sol`. Check that your account has access to the configured model. |

Restart the server after changing environment variables. Local weights load on the first request. The local text model uses the Mac GPU when available and otherwise runs on CPU.

## How it works

The browser sends recordings and review actions to a local FastAPI server. Pydantic validates structured requests and model outputs. SQLite connects patient charts to visit folders and stores profile versions.

```mermaid
flowchart TD
    A[Recorded visit] --> B[Transcript with speaker labels]
    B --> C[Draft with audio citations]
    C -->|Review and sign| D[Signed notes for this patient]
    D --> E[Profile draft]
    E -->|Review and approve| F[Patient profile]
    D --> G[History search]
    H[Typed question] --> G
    G --> I[Quotes and dated links]
```

| Component | Implementation |
| --- | --- |
| [Audio processing](src/clinical_assistant/speech.py) and [speaker grouping](src/clinical_assistant/diarization.py) | FFmpeg decodes audio. Whisper transcribes English speech locally. Resemblyzer groups voices, with an acoustic fallback. |
| [Note generation](src/clinical_assistant/notes.py) and [review](src/clinical_assistant/conversation.py) | The model cites numbered speaker turns. The app checks references and flags some wording conflicts. Local inference uses PyTorch and Transformers. |
| [Patient charts](src/clinical_assistant/patients.py) and [profiles](src/clinical_assistant/profiles.py) | Each chart has a unique ID and visible chart number. Profile entries link back to dated, signed passages. |
| [History search](src/clinical_assistant/history_qa.py) | The app filters by patient, signature and visit date. Local search ranks sentences using `sentence-transformers/all-MiniLM-L6-v2` when cached, or shared words otherwise. Llama then checks relevance. The cloud path verifies quoted passages against the original text. |

## Visit workflow

### Record and check the speakers

Select a chart, click **Start recording** and allow microphone access. Keep the tab open. **Stop and transcribe** uploads the recording to the local server and starts transcription.

- **Room microphone** groups speech by voice. Play samples under **Identify the doctor** and select the clinician. With two distinct voices, the other voice becomes the patient. With more speakers, only the confirmed doctor receives a role.
- **Remember this doctor's voice on this computer** saves a local voice reference. A clear match can label later visits automatically. Use **Review speaker labels** to correct the assignment or forget the reference. Confirm the voice again after changing encoders.
- **Separate doctor and patient channels** expects the doctor on the left input and the patient on the right. Duplicated stereo audio falls back to room analysis.

Unassigned speech stays visible in the transcript. The draft excludes it.

### Draft, correct and sign

1. Choose **Generate Llama draft** or **Generate OpenAI draft**. Each provider keeps its own editable draft. Both use the same section structure and attributed source turns.
2. Check the reason for visit, history of the present problem, examination, assessment and plan. Expand **Sources** to replay the evidence. A proposed examination should never be recorded as a completed finding.
3. Edit an entry directly and select **Save draft edits**, or use **Dictate correction** or **Type feedback**. A request can cover several sections. For example, “Keep the three-week duration in the history and remove the hiking trip.” Review the highlighted changes, then give further feedback if needed.
4. If a correction conflicts with the transcript, inspect the proposed wording and its sources. Revise it, discard it or choose **Confirm and apply**. The app marks confirmed wording. **Undo last change** reverses the latest conversational edit.
5. Enter the reviewer's name and choose **Sign visit note**. Both model selections then display the same read-only snapshot, including the reviewed wording and its evidence.

### Review the profile and ask about prior visits

Select **Generate profile draft** after signing a visit. Review the summary, allergies, medications, physical exams, assessments, and plan and follow-up. You can edit or remove an entry, add a missed passage and save the draft. To compare providers on a fresh draft, select **Change draft model** before editing. **Approve profile** records a separate review decision. When a later visit is signed, **Update profile draft** incorporates new material while the previous approved version stays visible.

Choose **New visit** to keep the current chart selected. You can ask a question before, during or after recording. Use **Ask patient history** and **Search signed notes**. The search excludes the open visit, later visits, drafts and other charts. A question about the first mention searches for the earliest supporting note. A question about the first visit examines only that visit.

When no passage qualifies, the app reports that it found no supporting record. Search results stay separate from the current note and profile. Selecting a source opens the signed visit in another tab.

## Data handling

- **On this computer.** `local_data/visits/<visit-id>/` contains the original recording, playback WAV, transcript, provider drafts and signed note. Room recordings keep a source transcript for speaker review. The chart database (`patients.sqlite3`) and optional doctor voice reference are also under `local_data/visits/`. Git ignores `local_data/`.
- **With OpenAI selected.** Depending on the task, the app sends attributed transcript text, review messages, current note content, a history question or signed passages with visit context. Requests set `store=false`. Text may identify people. Visit audio and the doctor voice reference stay local.
- **During corrections.** Dictation uses local speech recognition. Temporary correction audio is deleted after processing. The review text can remain in the saved draft.
- **At sign-off.** The app records the supplied name, time, revision and evidence. It does not verify the signer's identity.

### Reopen a visit or recover from an interruption

Reopen the saved visit URL to return to its transcript. If transcription failed after upload, use **Retry** to process the same recording. After a server interruption, restart the server and select **Reconnect to recorder**. The app checks for a saved draft before you generate another one.

If an OpenAI request fails, check the displayed connection or authentication message. The server honors HTTPS proxy settings and `NO_PROXY`. Retry from the saved transcript after resolving the error.

An older unassigned visit can be filed using **Link this visit**. Check the chart number before linking. Existing signed wording and the signature are preserved. Older draft formats remain available through **Earlier saved draft**.

## Tests and limitations

Run the [test suite](tests/) from the project root with the virtual environment active.

```bash
python -m pip install pytest httpx
PYTHONPATH=src python -m pytest -q tests
```

The 82 automated tests cover recording recovery, speaker labeling, source references, corrections, sign-off, patient separation, profile updates and history queries. Some tests use simulated model or network responses. Passing them does not establish clinical accuracy.

- **Speaker attribution.** Overlapping speech, short replies and background noise can produce wrong or missing labels.
- **Draft accuracy.** In one run of the knee example, the local model added a hiking trip that the patient never mentioned. The app flagged the wording but still allowed sign-off. Review every claim against the recording.
- **Search relevance.** A genuine quote can still answer the wrong question. In a simulated chart containing an X-ray order, a question about the result returned a sentence about pain. Check the cited note before relying on an answer.

Planned work includes a side-by-side comparison of proposed profile changes before approval.
