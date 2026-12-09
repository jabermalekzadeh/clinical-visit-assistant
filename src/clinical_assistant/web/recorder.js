"use strict";

const recordButton = document.querySelector("#record");
const retryButton = document.querySelector("#retry");
const exampleButton = document.querySelector("#example");
const inputMode = document.querySelector("#input-mode");
const inputHelp = document.querySelector("#input-help");
const statusLine = document.querySelector("#status");
const clock = document.querySelector("#clock");
const audio = document.querySelector("#audio");
const hint = document.querySelector("#hint");
const segments = document.querySelector("#segments");
const reviewPanel = document.querySelector("#voice-review");
const reviewTitle = document.querySelector("#review-title");
const reviewHelp = document.querySelector("#review-help");
const voiceOptions = document.querySelector("#voice-options");
const rememberDoctor = document.querySelector("#remember-doctor");
const forgetDoctor = document.querySelector("#forget-doctor");
const formats = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus", "audio/webm"];
const speakerNames = { doctor: "Doctor", patient: "Patient", unknown: "Speaker unassigned" };

let recorder = null;
let visitId = null;
let pendingAudio = null;
let visitMode = "room";
let tick = null;
let previewEnd = null;
let visitCaptureState = "ready";

function timeLabel(seconds, fractional = false) {
  const tenths = Math.floor(seconds * 10);
  const minutes = String(Math.floor(tenths / 600)).padStart(2, "0");
  const whole = String(Math.floor(tenths / 10) % 60).padStart(2, "0");
  return minutes + ":" + whole + (fractional ? "." + tenths % 10 : "");
}

function setState(state, message) {
  visitCaptureState = state;
  statusLine.textContent = message;
  updateReviewControls();
}

function updateVisitButtons() {
  const state = visitCaptureState;
  const recording = state === "recording";
  const reviewInProgress = dictationPhase !== "idle" || draftBusy;
  recordButton.textContent = recording ? "Stop and transcribe" : "Start recording";
  if (state === "retry" && pendingAudio) recordButton.textContent = "Discard and start again";
  recordButton.dataset.active = String(recording);
  recordButton.disabled = state === "busy" || (!recording && (reviewInProgress || !canRecordPatient()));
  retryButton.hidden = state !== "retry";
  retryButton.disabled = reviewInProgress;
  retryButton.textContent = pendingAudio ? "Retry saving" : "Retry transcription";
  inputMode.disabled = recording || state === "busy" || reviewInProgress;
  exampleButton.disabled = inputMode.disabled || Boolean(pendingAudio) || !canRecordPatient();
  for (const button of voiceOptions.querySelectorAll("button")) button.disabled = state === "busy" || reviewInProgress;
  rememberDoctor.disabled = forgetDoctor.disabled = state === "busy" || reviewInProgress;
  patientControls();
}

class RecorderConnectionError extends Error {}

async function fetchResponse(url, options, readJson = false) {
  try {
    const response = await fetch(url, options);
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === "string" ? error.detail : "The request failed. Please retry.");
    }
    return readJson ? await response.json() : response;
  } catch (error) {
    if (error instanceof TypeError && !options?.signal?.aborted) {
      throw new RecorderConnectionError("Could not reach the recorder on this computer. Make sure its server is running, then retry.");
    }
    throw error;
  }
}

function playClip(start, end = null) {
  if (dictationPhase !== "idle") return;
  previewEnd = end;
  audio.currentTime = start;
  audio.play().catch(() => { statusLine.textContent = "Press play on the recording to listen."; });
}
audio.addEventListener("play", () => { if (dictationPhase !== "idle") audio.pause(); });

audio.addEventListener("timeupdate", () => {
  if (previewEnd !== null && audio.currentTime >= previewEnd) {
    previewEnd = null;
    audio.pause();
  }
});

async function chooseDoctor(voice) {
  try {
    setState("busy", "Saving speaker labels…");
    const response = await fetchResponse("/api/visits/" + visitId + "/doctor-voice", {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice_id: voice, remember: rememberDoctor.checked })
    });
    showTranscript(await response.json());
    setState("ready", "Speaker labels saved.");
  } catch (error) {
    setState("ready", error.message);
  }
}

forgetDoctor.addEventListener("click", async () => {
  try {
    setState("busy", "Removing the saved voice reference…");
    await fetchResponse("/api/doctor-voice", { method: "DELETE" });
    forgetDoctor.hidden = true;
    rememberDoctor.checked = false;
    setState("ready", "Voice reference removed. The speaker labels for this visit are saved.");
  } catch (error) {
    setState("ready", error.message);
  }
});

function showVoiceOptions(transcript, names) {
  const review = transcript.voice_review;
  voiceOptions.replaceChildren();
  rememberDoctor.checked = false;
  reviewPanel.hidden = !review || review.voices.length < 2;
  if (reviewPanel.hidden) return;
  const assigned = Boolean(review.doctor_voice);
  reviewPanel.open = !assigned;
  reviewTitle.textContent = assigned ? "Review speaker labels" : "Identify the doctor";
  reviewHelp.textContent = review.voices.length === 2
    ? "Play a sample of each voice. Choose the doctor and the other voice will be labeled Patient."
    : "Play the samples and choose the doctor. Other voices keep their numbers.";
  forgetDoctor.hidden = !transcript.doctor_reference_saved;
  for (const voice of review.voices) {
    const row = document.createElement("div");
    row.className = "voice-option";
    const play = document.createElement("button");
    play.type = "button";
    play.className = "sample";
    play.textContent = "Play " + names[voice.id];
    play.addEventListener("click", () => playClip(voice.start, voice.end));
    const choose = document.createElement("button");
    choose.type = "button";
    choose.className = "choose";
    choose.textContent = names[voice.id] + " is the doctor";
    choose.setAttribute("aria-pressed", String(voice.id === review.doctor_voice));
    choose.addEventListener("click", () => chooseDoctor(voice.id));
    row.append(play, choose);
    voiceOptions.append(row);
  }
}

function showTranscript(transcript) {
  segments.replaceChildren();
  const review = transcript.voice_review;
  const names = Object.fromEntries((review?.voices || []).map((voice, i) => [voice.id, "Voice " + (i + 1)]));
  showVoiceOptions(transcript, names);
  for (const segment of transcript.segments) {
    const row = document.createElement("li");
    const timestamp = document.createElement("button");
    timestamp.type = "button";
    timestamp.className = "timestamp";
    timestamp.textContent = timeLabel(segment.start, true) + " – " + timeLabel(segment.end, true);
    timestamp.setAttribute("aria-label", "Play recording from " + timeLabel(segment.start, true));
    timestamp.addEventListener("click", () => playClip(segment.start));
    const words = document.createElement("span");
    words.textContent = segment.text;
    const speaker = document.createElement("span");
    speaker.className = "speaker";
    speaker.dataset.role = segment.speaker || "unknown";
    speaker.textContent = segment.speaker === "unknown" && names[segment.voice_id]
      ? names[segment.voice_id] : speakerNames[segment.speaker] || speakerNames.unknown;
    const turn = document.createElement("div");
    turn.append(speaker, words);
    if (segment.id) row.id = segment.id;
    row.append(timestamp, turn);
    segments.append(row);
  }
  clock.textContent = timeLabel(transcript.duration);
  if (!transcript.segments.length) {
    hint.textContent = "No speech was transcribed.";
  } else if (transcript.speaker_source === "role_channels") {
    hint.textContent = "Speaker labels come from the assigned audio channels. Select a timestamp to listen.";
  } else if (review?.assignment === "matched") {
    hint.textContent = "The doctor's voice matched the saved reference. Select a timestamp to check the labels.";
  } else if (review?.assignment === "confirmed") {
    hint.textContent = "You confirmed the doctor's voice for this visit. Select a timestamp to listen.";
  } else if (review?.voices.length >= 2) {
    hint.textContent = review.voices.length + " voices detected. Identify the doctor to label the transcript.";
  } else if (review?.voices.length === 1) {
    hint.textContent = "Only one voice could be distinguished. The roles are unconfirmed.";
  } else {
    hint.textContent = "There was too little clear speech to distinguish the voices. Select a timestamp to listen.";
  }
  openVisitNote(transcript);
}

async function finishVisit() {
  const base = "/api/visits/" + visitId + "/";
  try {
    if (pendingAudio) {
      setState("busy", "Saving the recording…");
      const query = new URLSearchParams({ mode: visitMode, patient_id: visitPatientId });
      await fetchResponse(base + "recording?" + query, {
        method: "PUT", headers: { "Content-Type": pendingAudio.type }, body: pendingAudio
      });
      pendingAudio = null;
      history.replaceState(null, "", "#" + visitId);
    }
    setState("busy", "Recording saved. Transcribing speech and checking the voices…");
    const response = await fetchResponse(base + "transcript", { method: "POST" });
    const result = await response.json();
    audio.src = "/api/visits/" + visitId + "/audio?playback=1";
    audio.hidden = false;
    showTranscript(result);
    setState("ready", result.capture_mode === "example" ? "Fictional example and transcript saved." : "Recording and transcript saved.");
  } catch (error) {
    const prefix = pendingAudio ? "Recording is still in this tab. " : "";
    if (!pendingAudio) {
      audio.src = "/api/visits/" + visitId + "/audio";
      audio.hidden = false;
    }
    setState("retry", prefix + error.message);
  }
}

function mayLeaveVisit() {
  const unsaved = Object.keys(draftChanges()).length || feedbackText.value.trim() ||
    [...pendingEdits.entries()].some(([model, entry]) => model !== provider && Object.keys(entry.changes).length);
  return !unsaved || window.confirm("Start a new visit and discard the unsaved edits or feedback in this tab?");
}

function beginVisit(id, mode, patientId) {
  visitId = id;
  visitMode = mode;
  visitPatientId = patientId;
  unassignedVisit = false;
  setHistoryQuestionContext(patientId || patientSelect.value, id, id ? new Date().toISOString() : null);
  pendingAudio = null;
  const url = new URL(location.href);
  url.hash = "";
  url.searchParams.delete("view");
  focusSignedNote = false;
  history.replaceState(null, "", url);
  audio.pause();
  previewEnd = null;
  audio.removeAttribute("src");
  audio.load();
  audio.hidden = true;
  segments.replaceChildren();
  reviewPanel.hidden = true;
  voiceOptions.replaceChildren();
  openVisitNote(null);
  clock.textContent = "00:00";
}

async function tryExample() {
  if (!canRecordPatient() || !mayLeaveVisit()) return;
  const patientId = patientSelect.value;
  const wasRetryable = !retryButton.hidden;
  setState("busy", "Preparing a fictional two-speaker visit…");
  try {
    const response = await fetchResponse("/api/examples/two-speaker.wav");
    const clip = await response.blob();
    beginVisit(crypto.randomUUID(), inputMode.value === "room" ? "room" : "example", patientId);
    pendingAudio = clip;
    hint.textContent = "Transcribing the example with the selected recording input…";
    await finishVisit();
  } catch (error) {
    setState(wasRetryable ? "retry" : "ready", error.message);
  }
}

async function startRecording() {
  if (!canRecordPatient() || !mayLeaveVisit()) return;
  const patientId = patientSelect.value;
  const wasRetryable = !retryButton.hidden;
  setState("busy", "Waiting for microphone access…");
  let stream;
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      throw new Error("Open this page in a browser with microphone recording support on localhost or HTTPS.");
    }
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw new Error("This browser does not support a compatible recording format.");
    const mode = inputMode.value;
    const constraints = mode === "role_channels"
      ? { channelCount: { ideal: 2 }, echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      : true;
    stream = await navigator.mediaDevices.getUserMedia({ audio: constraints });
    const capture = new MediaRecorder(stream, { mimeType });
    const id = crypto.randomUUID();
    const chunks = [];
    let interrupted = false;
    capture.ondataavailable = event => {
      if (event.data.size) chunks.push(event.data);
    };
    capture.onerror = () => {
      interrupted = true;
      if (capture.state !== "inactive") capture.stop();
    };
    capture.onstop = () => {
      clearInterval(tick);
      stream.getTracks().forEach(track => track.stop());
      recorder = null;
      if (!chunks.length) {
        setState("ready", "No audio was captured. Check the microphone and start again.");
        return;
      }
      if (interrupted) hint.textContent = "The microphone was interrupted. Processing the audio captured so far.";
      pendingAudio = new Blob(chunks, { type: capture.mimeType || mimeType });
      finishVisit();
    };
    capture.start(1000);
    recorder = capture;
    beginVisit(id, mode, patientId);
    hint.textContent = "The transcript will appear after you stop recording.";
    const started = performance.now();
    tick = setInterval(() => { clock.textContent = timeLabel((performance.now() - started) / 1000); }, 200);
    setState("recording", "Microphone on. Recording the visit.");
  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());
    const message = error.name === "NotAllowedError" ? "Microphone access was denied. Allow it in your browser and start again." : error.message;
    setState(wasRetryable ? "retry" : "ready", message);
  }
}

recordButton.addEventListener("click", () => {
  if (recorder?.state === "recording") {
    setState("busy", "Finishing the recording…");
    recorder.stop();
  } else {
    startRecording();
  }
});
retryButton.addEventListener("click", finishVisit);
exampleButton.addEventListener("click", tryExample);
inputMode.addEventListener("change", () => {
  inputHelp.textContent = inputMode.value === "role_channels"
    ? "Use a stereo input with an isolated doctor microphone on the left and patient microphone on the right."
    : "Both people can use this microphone. After recording, listen to the detected voices and identify the doctor.";
});

const savedId = location.hash.slice(1);
if (/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(savedId)) {
  visitId = savedId;
  if (focusSignedNote) {
    audio.src = "/api/visits/" + visitId + "/audio";
    audio.hidden = false;
    const transcriptLink = document.createElement("a");
    transcriptLink.href = location.pathname + "#" + visitId;
    transcriptLink.textContent = "Open the saved visit transcript";
    hint.replaceChildren(transcriptLink);
    setState("ready", "Viewing a saved visit.");
    openVisitNote(null, visitId);
  } else {
    finishVisit();
  }
}
loadPatientCharts();
