import errno
import filecmp
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .speech import transcribe_visit


WEB = Path(__file__).with_name("web")
VISITS = Path(__file__).resolve().parents[2] / "local_data" / "visits"
FORMATS = {"audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg", "audio/wav": "wav"}

app = FastAPI(title="Doctor Assistant")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def recorder_page():
    return FileResponse(WEB / "index.html")


@app.put("/api/visits/{visit_id}/recording")
async def save_recording(visit_id: UUID, request: Request):
    mime = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if mime not in FORMATS:
        raise HTTPException(415, "This recording format is unsupported.")

    VISITS.mkdir(parents=True, exist_ok=True)
    visit = VISITS / str(visit_id)
    with TemporaryDirectory(dir=VISITS) as temporary:
        staging = Path(temporary)
        audio = staging / f"recording.{FORMATS[mime]}"
        with audio.open("wb") as target:
            async for chunk in request.stream():
                target.write(chunk)
        if not audio.stat().st_size:
            raise HTTPException(422, "The microphone returned an empty recording.")
        try:
            staging.rename(visit)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            existing = visit / audio.name
            if not existing.is_file() or not filecmp.cmp(audio, existing, shallow=False):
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
