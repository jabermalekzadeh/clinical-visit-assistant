"""Group speech from one room microphone into neutral, visit-local voices."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.fft import dct
from scipy.spatial.distance import cdist
from whisper.audio import SAMPLE_RATE, mel_filters


@lru_cache(maxsize=1)
def speaker_encoder():
    try:
        from resemblyzer import VoiceEncoder
        return VoiceEncoder(device="cpu", verbose=False)
    except (ImportError, OSError):
        return None


def engine_name():
    return "resemblyzer-v1" if speaker_encoder() is not None else "acoustic-v1"


@dataclass(frozen=True)
class Thresholds:
    separation: float
    pair_spread: float
    third_spread: float
    window_limit: float
    window_margin: float
    reference_limit: float
    reference_margin: float


# Distances are Euclidean in the respective feature space. A profile is engine-specific.
LIMITS = {
    "acoustic-v1": Thresholds(0.94, 1.8, 2.5, 1.60, 0.12, 0.80, 0.34),
    "resemblyzer-v1": Thresholds(0.55, 1.25, 1.85, 0.93, 0.06, 0.69, 0.14),
}


def speech_intervals(samples):
    frame = SAMPLE_RATE // 50
    frames = samples[:len(samples) // frame * frame].reshape(-1, frame)
    if not len(frames):
        return
    energy = np.std(frames, axis=1)
    floor, high = np.percentile(energy, [10, 95])
    threshold = max(0.0007, high * 0.028, min(high * 0.27, floor * 2.8))
    active = np.flatnonzero(energy > threshold)
    if not len(active):
        return
    for group in np.split(active, np.flatnonzero(np.diff(active) > 15) + 1):
        if len(group) >= 9:
            yield max(0., group[0] * .02 - .04), min(len(samples) / SAMPLE_RATE, (group[-1] + 1) * .02 + .04)


def acoustic_embedding(samples):
    """Summarize voiced spectral shape and periodicity when the neural encoder is unavailable."""
    size = 640
    if len(samples) < size:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::160].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    frames = frames[energy > max(np.percentile(energy, 85) * .065, .0007)]
    if len(frames) < 12:
        return None
    power = np.abs(np.fft.rfft(frames[:, 120:520] * np.hanning(400))) ** 2
    mel = np.maximum(power @ mel_filters("cpu", 80).numpy().T, 1e-10)
    cepstra = dct(np.log(mel), axis=1, norm="ortho")[:, 1:20]

    lags = np.arange(35, 251)
    correlation = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * size)) ** 2, 2 * size)
    energy_sum = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    norm = np.sqrt(np.maximum(1e-12, energy_sum[:, size - lags] * (energy_sum[:, -1:] - energy_sum[:, lags])))
    similarity = correlation[:, lags] / norm
    local_peak = (similarity[:, 1:-1] >= similarity[:, :-2]) & (similarity[:, 1:-1] > similarity[:, 2:])
    peaks = local_peak & (similarity[:, 1:-1] >= np.maximum(.60, .90 * similarity.max(axis=1, keepdims=True)))
    voiced = peaks.any(axis=1)
    if voiced.sum() < max(5, len(frames) * .08):
        return None
    pitch = SAMPLE_RATE / lags[1:-1][np.argmax(peaks[voiced], axis=1)]
    log_pitch = np.log2(pitch / 155.)
    low, middle, high = np.percentile(log_pitch, [20, 50, 80])
    # Competing fundamentals or octave jumps make a short window a poor voice exemplar.
    if high - low > 1.05:
        return None
    in_register = np.abs(log_pitch - middle) <= .55
    pitch_shape = np.percentile(log_pitch[in_register], [20, 50, 80])
    cepstra = cepstra[voiced]
    scale = np.array([24, 17, 14, 12, 11, 10, 9, 8, 7.5, 7, 6.5, 6.2, 6, 5.8, 5.5, 5.2, 5, 4.7, 4.5])
    return np.concatenate((cepstra.mean(axis=0) / scale, .28 * (np.log1p(cepstra.std(axis=0)) - 1.6), 2.8 * pitch_shape))


def embedding(samples, start, end, engine):
    clip = samples[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
    if len(clip) < .42 * SAMPLE_RATE or np.std(clip) < .0007:
        return None
    if engine == "acoustic-v1":
        return acoustic_embedding(clip)
    clip = (clip - clip.mean()) * (.04 / np.std(clip))
    vector = speaker_encoder().embed_utterance(np.ascontiguousarray(clip, dtype=np.float32))
    return vector if np.all(np.isfinite(vector)) else None


@dataclass
class Window:
    start: float
    end: float
    clip_start: float
    clip_end: float
    vector: np.ndarray


def speech_windows(samples, engine):
    for start, end in speech_intervals(samples):
        width = min(end - start, 1.65)
        count = int(np.ceil((end - start - width) / .45)) + 1
        starts = np.linspace(start, end - width, count)
        centers = starts + width / 2
        edges = [start, *((centers[:-1] + centers[1:]) / 2), end]
        for i, first in enumerate(starts):
            last = first + width
            vector = embedding(samples, first, last, engine)
            if vector is not None:
                yield Window(edges[i], edges[i + 1], first, last, vector)


def cluster_centers(windows, limits):
    vectors = np.stack([window.vector for window in windows])
    indices = np.linspace(0, len(windows) - 1, min(len(windows), 250), dtype=int)
    training = vectors[indices]
    best = [np.median(training, axis=0)]
    if len(training) < 2:
        return best
    tree = linkage(training, method="ward")
    # Accept a split only if both groups have sustained support and separate cleanly.
    # Checking a third group avoids treating every non-doctor voice as the patient.
    for count in range(2, min(len(training), 3) + 1):
        labels = cut_tree(tree, n_clusters=count).ravel()
        centers = np.stack([np.median(training[labels == k], axis=0) for k in range(count)])
        distances = cdist(vectors, centers)
        nearest = np.argmin(distances, axis=1)
        gaps = cdist(centers, centers)
        np.fill_diagonal(gaps, np.inf)
        good = True
        for k, gap in enumerate(gaps.min(axis=1)):
            inside = np.flatnonzero(nearest == k)
            support = sum(windows[i].end - windows[i].start for i in inside)
            if not len(inside) or support < .8:
                good = False
                break
            spread = np.median(distances[inside, k])
            # A third identity needs stronger evidence because ordinary changes of
            # register within one speaking turn can also form a secondary cluster.
            required_gap = (limits.third_spread if count == 3 else limits.pair_spread) * spread
            if gap < max(limits.separation, required_gap):
                good = False
                break
        if not good:
            break
        best = centers
    return best


def analyze(samples, engine):
    """Return voice snippets for confirmation and timed spans for transcript alignment."""
    windows = list(speech_windows(samples, engine))
    if not windows:
        return [], []
    limits = LIMITS[engine]
    centers = cluster_centers(windows, limits)
    distances = cdist([window.vector for window in windows], centers)
    choices = np.argsort(distances, axis=1)
    names, examples, spans = {}, {}, []
    for window, row, order in zip(windows, distances, choices):
        k = order[0]
        if row[k] > limits.window_limit or (len(order) > 1 and row[order[1]] - row[k] < limits.window_margin):
            continue
        voice = names.setdefault(k, f"voice_{len(names) + 1}")
        examples.setdefault(voice, []).append((row[k], window.clip_start, window.clip_end))
        if spans and spans[-1][2] == voice and window.start - spans[-1][1] <= .60:
            spans[-1] = (spans[-1][0], window.end, voice)
        else:
            spans.append((window.start, window.end, voice))
    voices = []
    for voice, clips in examples.items():
        # Keep distinct representative snippets. Only times are stored with the visit.
        selected = []
        for _, first, last in sorted(clips):
            if all(last <= a + .15 or first >= b - .15 for a, b in selected):
                selected.append([round(first, 3), round(last, 3)])
            if len(selected) == 4:
                break
        voices.append({"id": voice, "start": selected[0][0], "end": selected[0][1], "clips": selected})
    return voices, spans


def voice_reference(samples, voice, engine):
    vectors = [embedding(samples, start, end, engine) for start, end in voice["clips"]]
    vectors = [vector for vector in vectors if vector is not None]
    return np.median(vectors, axis=0) if vectors else None


def match_doctor(samples, voices, engine, reference):
    if len(voices) < 2 or not reference or reference["engine"] != engine:
        return None
    candidates = []
    for voice in voices:
        vector = voice_reference(samples, voice, engine)
        if vector is None:
            return None
        candidates.append((np.linalg.norm(vector - reference["vector"]), voice["id"]))
    (best, voice_id), (second, _) = sorted(candidates)[:2]
    limits = LIMITS[engine]
    return voice_id if best <= limits.reference_limit and second - best >= limits.reference_margin else None
