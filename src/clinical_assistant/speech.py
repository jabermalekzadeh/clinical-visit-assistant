import json
import wave
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import whisper


inference_lock = Lock()


@lru_cache(maxsize=1)
def speech_model():
    return whisper.load_model("tiny", device="cpu")


def transcribe_visit(recording: Path) -> dict:
    visit = recording.parent
    transcript = visit / "transcript.json"
    with inference_lock:
        if transcript.is_file():
            return json.loads(transcript.read_text(encoding="utf-8"))
        try:
            samples = whisper.load_audio(str(recording))
        except RuntimeError as error:
            raise ValueError("The saved recording could not be decoded. Start a new recording.") from error
        if not samples.size:
            raise ValueError("The recording contains no audio samples. Start a new recording.")

        rate = whisper.audio.SAMPLE_RATE
        duration = len(samples) / rate
        with TemporaryDirectory(dir=visit) as temporary:
            staging = Path(temporary)
            # A PCM copy gives browser playback a seekable timeline identical to Whisper's input.
            with wave.open(str(staging / "playback.wav"), "wb") as player:
                player.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                player.writeframes((samples * 32768).astype("<i2").tobytes())
            (staging / "playback.wav").replace(visit / "playback.wav")

            segments = []
            if samples.any():
                result = speech_model().transcribe(
                    samples, language="en", fp16=False, temperature=0, verbose=None
                )
                for segment in result["segments"]:
                    start = round(min(duration, max(0, segment["start"])), 3)
                    end = round(min(duration, max(start, segment["end"])), 3)
                    text = segment["text"].strip()
                    if text and end > start:
                        segments.append({"start": start, "end": end, "text": text})
            document = {
                "visit_id": visit.name,
                "model": "tiny",
                "language": "en",
                "duration": round(duration, 3),
                "segments": segments,
            }
            draft = staging / transcript.name
            draft.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            draft.replace(transcript)
            return document
