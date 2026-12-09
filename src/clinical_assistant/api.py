import errno
import filecmp
import json
import subprocess
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import AwareDatetime, BaseModel, Field, SecretStr, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .example import speaker_example
from . import cloud_notes, conversation, history_qa, notes, patients, profiles, review, speech
from .note_model import InvalidDraft, ModelUnavailable
from .speech import capture_mode, confirm_doctor, forget_doctor, transcribe_visit


WEB = Path(__file__).with_name("web")
VISITS = Path(__file__).resolve().parents[2] / "local_data" / "visits"
FORMATS = {"audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg", "audio/wav": "wav"}

app = FastAPI(title="Doctor Assistant")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def recorder_page():
    return FileResponse(WEB / "index.html")


@app.get("/api/examples/two-speaker.wav")
def two_speaker_example():
    try:
        return Response(speaker_example(), media_type="audio/wav")
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error
    except (OSError, subprocess.SubprocessError) as error:
        raise HTTPException(503, "The example needs working local speech voices and FFmpeg.") from error


@app.put("/api/visits/{visit_id}/recording")
async def save_recording(
    visit_id: UUID, request: Request, mode: Literal["room", "role_channels", "example"] = "room",
    patient_id: UUID | None = None,
):
    require_recorder_origin(request)
    mime = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if mime not in FORMATS:
        raise HTTPException(415, "This recording format is unsupported.")

    VISITS.mkdir(mode=0o700, parents=True, exist_ok=True)
    visit = VISITS / str(visit_id)
    with TemporaryDirectory(dir=VISITS) as temporary:
        staging = Path(temporary)
        audio = staging / f"recording.{FORMATS[mime]}"
        with audio.open("wb") as target:
            async for chunk in request.stream():
                target.write(chunk)
        if not audio.stat().st_size:
            raise HTTPException(422, "The microphone returned an empty recording.")
        if mode != "room":
            (staging / "capture.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")
        await run_in_threadpool(patients.bind_visit, visit, str(patient_id) if patient_id else None)
        try:
            staging.rename(visit)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            existing = visit / audio.name
            if (
                capture_mode(visit) != mode
                or not existing.is_file()
                or not filecmp.cmp(audio, existing, shallow=False)
            ):
                raise HTTPException(409, "This visit already has a different recording.") from error
    return {"visit_id": str(visit_id)}


def original_audio(visit_id: UUID):
    audio = next((VISITS / str(visit_id)).glob("recording.*"), None)
    if audio is None:
        raise HTTPException(404, "This visit has no saved recording on this computer.")
    return audio


@app.post("/api/visits/{visit_id}/transcript")
def make_transcript(visit_id: UUID):
    audio = original_audio(visit_id)
    try:
        return transcribe_visit(audio)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, RuntimeError) as error:
        raise HTTPException(503, "Transcription is unavailable. Check FFmpeg and the Whisper model, then retry.") from error


@app.get("/api/visits/{visit_id}/audio")
def play_recording(visit_id: UUID):
    audio = original_audio(visit_id)
    playback = audio.with_name("playback.wav")
    if playback.is_file():
        return FileResponse(playback, media_type="audio/wav")
    mime = next(mime for mime, extension in FORMATS.items() if audio.suffix == "." + extension)
    return FileResponse(audio, media_type=mime)


class DoctorVoice(BaseModel):
    voice_id: str
    remember: bool = False


@app.put("/api/visits/{visit_id}/doctor-voice")
def choose_doctor_voice(visit_id: UUID, selection: DoctorVoice):
    audio = original_audio(visit_id)
    try:
        return confirm_doctor(audio, selection.voice_id, selection.remember)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.delete("/api/doctor-voice", status_code=204)
def remove_doctor_reference():
    forget_doctor(VISITS)
    return Response(status_code=204)


class DraftVersion(BaseModel):
    revision: int = Field(ge=1)
    transcript_version: str


class DraftEdits(DraftVersion):
    changes: dict[str, Annotated[str, Field(max_length=8000)]]


NoteProvider = Literal["llama", "openai"]


class DraftGeneration(BaseModel):
    api_key: SecretStr | None = None


class CorrectionRequest(DraftVersion, DraftGeneration):
    section: Literal["reason", "history", "examination", "assessment", "plan", "reported", "findings"]
    target_id: str | None = None
    instruction: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    clarification: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""


class CorrectionDecision(DraftVersion):
    proposal_id: str
    decision: Literal["accept", "discard"]


class NoteSignature(DraftVersion):
    signer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class ReviewMessage(DraftVersion, DraftGeneration):
    message_id: UUID
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    confirmation_id: UUID | None = None


def require_recorder_origin(request):
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.url.netloc:
        raise HTTPException(403, "Use the local recorder for this operation.")


def require_recorder_request(request):
    require_recorder_origin(request)
    if request.headers.get("content-type", "").partition(";")[0].lower() != "application/json":
        raise HTTPException(415, "This operation requires a JSON request from the recorder.")


class PatientName(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class VisitPatient(BaseModel):
    patient_id: UUID


class ProfileGeneration(DraftGeneration):
    replace_draft_id: UUID | None = None


class HistoryQuestion(DraftGeneration):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    current_visit_id: UUID | None = None
    visit_started_at: AwareDatetime | None = None


@app.get("/api/patients")
def list_patients():
    return patients.list_patients(VISITS)


@app.put("/api/patients/{patient_id}")
def create_patient(patient_id: UUID, request: Request, patient: PatientName):
    require_recorder_request(request)
    return patients.create_patient(VISITS, str(patient_id), patient.name)


@app.get("/api/patients/{patient_id}/history")
def patient_history(patient_id: UUID):
    return patients.signed_history(VISITS, str(patient_id))


@app.post("/api/patients/{patient_id}/history/ask")
def ask_patient_history(patient_id: UUID, request: Request, query: HistoryQuestion, provider: NoteProvider = "llama"):
    require_recorder_request(request)
    key = query.api_key.get_secret_value() if provider == "openai" and query.api_key else None
    started_at = query.visit_started_at.astimezone(timezone.utc).isoformat() if query.visit_started_at else None
    try:
        return history_qa.ask(VISITS, str(patient_id), query.question, provider, key,
                              str(query.current_visit_id) if query.current_visit_id else None, started_at)
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except InvalidDraft as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, RuntimeError) as error:
        raise HTTPException(503, "The history lookup could not finish. Try asking again.") from error


@app.get("/api/patients/{patient_id}/profile")
def read_patient_profile(patient_id: UUID):
    return profiles.read_profile(VISITS, str(patient_id))


@app.post("/api/patients/{patient_id}/profile/draft")
def draft_patient_profile(patient_id: UUID, request: Request, options: ProfileGeneration, provider: NoteProvider = "llama"):
    require_recorder_request(request)
    key = options.api_key.get_secret_value() if provider == "openai" and options.api_key else None
    return profiles.generate_profile(VISITS, str(patient_id), provider, key,
                                     str(options.replace_draft_id) if options.replace_draft_id else None)


@app.put("/api/patients/{patient_id}/profile/draft")
def edit_patient_profile(patient_id: UUID, request: Request, edit: profiles.ProfileEdit):
    require_recorder_request(request)
    return profiles.save_profile(VISITS, str(patient_id), edit)


@app.post("/api/patients/{patient_id}/profile/approve")
def approve_patient_profile(patient_id: UUID, request: Request, approval: profiles.ProfileApproval):
    require_recorder_request(request)
    return profiles.save_profile(VISITS, str(patient_id), approval, approval.signer)


@app.get("/api/visits/{visit_id}/patient")
def read_visit_patient(visit_id: UUID):
    return {"patient": patients.visit_patient(VISITS / str(visit_id))}


@app.put("/api/visits/{visit_id}/patient")
def link_existing_visit(visit_id: UUID, request: Request, selection: VisitPatient):
    require_recorder_request(request)
    audio = original_audio(visit_id)
    patients.bind_visit(audio.parent, str(selection.patient_id), legacy_audio=audio)
    return {"patient": patients.visit_patient(audio.parent)}


def visit_note(visit_id, operation, *args):
    visit = VISITS / str(visit_id)
    try:
        result = operation(visit, *args)
        return {**result, "earlier_draft_available": notes.note_file(visit, None).is_file(),
                "server_has_openai_key": cloud_notes.has_server_key()}
    except FileNotFoundError as error:
        raise HTTPException(404, "This visit could not be found.") from error
    except notes.DraftConflict as error:
        raise HTTPException(409, str(error)) from error
    except InvalidDraft as error:
        raise HTTPException(422, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except (OSError, RuntimeError) as error:
        raise HTTPException(503, "The draft could not be processed locally. Check the server and retry.") from error


@app.get("/api/visits/{visit_id}/draft-note")
def read_visit_note(visit_id: UUID, provider: NoteProvider | None = None):
    return visit_note(visit_id, notes.saved_note, provider)


@app.post("/api/visits/{visit_id}/draft-note")
def generate_visit_note(visit_id: UUID, request: Request, provider: NoteProvider | None = None,
                        options: DraftGeneration | None = None):
    if provider == "openai":
        require_recorder_request(request)
    api_key = options.api_key.get_secret_value() if provider == "openai" and options and options.api_key else None
    return visit_note(visit_id, notes.generate_note, provider, api_key)


@app.put("/api/visits/{visit_id}/draft-note")
def save_visit_note(visit_id: UUID, edits: DraftEdits, provider: NoteProvider | None = None):
    return visit_note(visit_id, notes.edit_note, edits.revision, edits.transcript_version, edits.changes, provider)


@app.post("/api/visits/{visit_id}/draft-note/corrections")
def propose_correction(visit_id: UUID, request: Request, correction: CorrectionRequest, provider: NoteProvider | None = None):
    require_recorder_request(request)
    key = correction.api_key.get_secret_value() if provider == "openai" and correction.api_key else None
    return visit_note(visit_id, review.propose, provider, correction.revision, correction.transcript_version,
                      correction.section, correction.target_id, correction.instruction, correction.clarification, key)


@app.post("/api/visits/{visit_id}/draft-note/corrections/decision")
def decide_correction(visit_id: UUID, request: Request, choice: CorrectionDecision, provider: NoteProvider | None = None):
    require_recorder_request(request)
    return visit_note(visit_id, review.decide, provider, choice.revision, choice.transcript_version,
                      choice.proposal_id, choice.decision == "accept")


@app.post("/api/visits/{visit_id}/draft-note/sign")
def sign_visit_note(visit_id: UUID, request: Request, signature: NoteSignature, provider: NoteProvider | None = None):
    require_recorder_request(request)
    return visit_note(visit_id, review.sign, provider, signature.revision, signature.transcript_version, signature.signer)


@app.post("/api/visits/{visit_id}/draft-note/feedback")
def review_message(visit_id: UUID, request: Request, turn: ReviewMessage, provider: NoteProvider | None = None):
    require_recorder_request(request)
    key = turn.api_key.get_secret_value() if provider == "openai" and turn.api_key else None
    return visit_note(visit_id, conversation.feedback, provider, turn.revision, turn.transcript_version,
                      str(turn.message_id), turn.message, key, str(turn.confirmation_id) if turn.confirmation_id else None)


@app.post("/api/visits/{visit_id}/draft-note/undo")
def undo_review_change(visit_id: UUID, request: Request, version: DraftVersion, provider: NoteProvider | None = None):
    require_recorder_request(request)
    return visit_note(visit_id, conversation.undo, provider, version.revision, version.transcript_version)


@app.post("/api/visits/{visit_id}/draft-note/dictation")
async def transcribe_review_message(visit_id: UUID, request: Request, provider: NoteProvider | None = None):
    require_recorder_origin(request)
    mime = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if mime not in FORMATS:
        raise HTTPException(415, "Choose a supported microphone recording format.")
    visit = VISITS / str(visit_id)
    if (visit / "signed-note.json").exists():
        raise HTTPException(409, "This visit note has been signed.")
    if not notes.note_file(visit, provider).is_file():
        raise HTTPException(409, "Open a draft before dictating feedback.")
    with TemporaryDirectory() as temporary:
        audio = Path(temporary) / ("feedback." + FORMATS[mime])
        size = 0
        with audio.open("wb") as target:
            async for chunk in request.stream():
                size += len(chunk)
                if size > 16 * 1024 * 1024:
                    raise HTTPException(413, "This dictation is too long. Send it in shorter messages.")
                target.write(chunk)
        if not size:
            raise HTTPException(422, "No microphone audio was received.")
        try:
            return {"text": await run_in_threadpool(speech.transcribe_feedback, audio)}
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (OSError, RuntimeError) as error:
            raise HTTPException(503, "Dictation is unavailable. Retry or type your feedback.") from error
