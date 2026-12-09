import io
import shutil
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


# The script supplies the audio input. Whisper independently generates the displayed text.
DIALOGUE = (
    ("patient", "Can I ask a question about my knee?"),
    ("doctor", "Of course. Which knee is hurting?"),
    ("patient", "My right knee has been aching for three weeks."),
)


@lru_cache(maxsize=1)
def speaker_example() -> bytes:
    say = shutil.which("say") if sys.platform == "darwin" else None
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if not (say or espeak):
        raise RuntimeError("Install eSpeak NG to play the two-speaker example on this computer.")

    rate = 16000
    gap = bytes((rate // 2) * 2 * 2)
    output = io.BytesIO()
    with TemporaryDirectory() as tmp, wave.open(output, "wb") as audio:
        audio.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(gap)
        for role, words in DIALOGUE:
            if say:
                speech = Path(tmp) / "turn.aiff"
                voice = "Daniel" if role == "doctor" else "Samantha"
                command = [say, "-v", voice, "-r", "153", "-o", str(speech), words]
            else:
                speech = Path(tmp) / "turn.wav"
                voice = "en-gb" if role == "doctor" else "en-us"
                command = [espeak, "-v", voice, "-s", "145", "-w", str(speech), words]
            subprocess.run(command, check=True, capture_output=True)
            pcm = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(speech), "-ac", "1",
                 "-ar", str(rate), "-f", "s16le", "pipe:1"],
                check=True, capture_output=True,
            ).stdout
            mono = np.frombuffer(pcm, dtype="<i2")
            if not mono.size or not mono.any():
                raise RuntimeError("The example voice produced no sound. Check the installed speech voices.")
            stereo = np.zeros((len(mono), 2), dtype="<i2")
            stereo[:, 0 if role == "doctor" else 1] = mono
            audio.writeframes(stereo.tobytes())
            audio.writeframes(gap)
    return output.getvalue()
