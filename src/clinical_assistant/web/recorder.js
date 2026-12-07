"use strict";

const recordButton = document.querySelector("#record");
const retryButton = document.querySelector("#retry");
const statusLine = document.querySelector("#status");
const clock = document.querySelector("#clock");
const audio = document.querySelector("#audio");
const hint = document.querySelector("#hint");
const segments = document.querySelector("#segments");
const formats = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus", "audio/webm"];

let recorder = null;
let visitId = null;
let pendingAudio = null;
let tick = null;

function timeLabel(seconds, fractional = false) {
  const tenths = Math.floor(seconds * 10);
  const minutes = String(Math.floor(tenths / 600)).padStart(2, "0");
  const whole = String(Math.floor(tenths / 10) % 60).padStart(2, "0");
  return minutes + ":" + whole + (fractional ? "." + tenths % 10 : "");
}

function setState(state, message) {
  const recording = state === "recording";
  recordButton.textContent = recording ? "Stop and transcribe" : "Start recording";
  if (state === "retry" && pendingAudio) recordButton.textContent = "Discard and start again";
  recordButton.dataset.active = String(recording);
  recordButton.disabled = state === "busy";
  retryButton.hidden = state !== "retry";
  retryButton.textContent = pendingAudio ? "Retry saving" : "Retry transcription";
  statusLine.textContent = message;
}

async function request(path, options) {
  const response = await fetch("/api/visits/" + visitId + "/" + path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The request failed. Please retry.");
  }
  return response.json();
}

function showTranscript(transcript) {
  segments.replaceChildren();
  for (const segment of transcript.segments) {
    const row = document.createElement("li");
    const timestamp = document.createElement("button");
    timestamp.type = "button";
    timestamp.className = "timestamp";
    timestamp.textContent = timeLabel(segment.start, true) + " – " + timeLabel(segment.end, true);
    timestamp.setAttribute("aria-label", "Play recording from " + timeLabel(segment.start, true));
    timestamp.addEventListener("click", () => {
      audio.currentTime = segment.start;
      audio.play().catch(() => { statusLine.textContent = "Press play on the recording to listen."; });
    });
    const words = document.createElement("span");
    words.textContent = segment.text;
    row.append(timestamp, words);
    segments.append(row);
  }
  clock.textContent = timeLabel(transcript.duration);
  hint.textContent = transcript.segments.length ? "Select a timestamp to hear the original words." : "No speech was transcribed.";
}

async function finishVisit() {
  try {
    if (pendingAudio) {
      setState("busy", "Saving the recording…");
      await request("recording", { method: "PUT", headers: { "Content-Type": pendingAudio.type }, body: pendingAudio });
      pendingAudio = null;
      history.replaceState(null, "", "#" + visitId);
    }
    setState("busy", "Recording saved. Generating the transcript…");
    const result = await request("transcript", { method: "POST" });
    audio.src = "/api/visits/" + visitId + "/audio?playback=1";
    audio.hidden = false;
    showTranscript(result);
    setState("ready", "Recording and transcript saved.");
  } catch (error) {
    const prefix = pendingAudio ? "Recording is still in this tab. " : "";
    if (!pendingAudio) {
      audio.src = "/api/visits/" + visitId + "/audio";
      audio.hidden = false;
    }
    setState("retry", prefix + error.message);
  }
}

async function startRecording() {
  const wasRetryable = !retryButton.hidden;
  setState("busy", "Waiting for microphone access…");
  let stream;
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      throw new Error("Open this page in a browser with microphone recording support on localhost or HTTPS.");
    }
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw new Error("This browser does not support a compatible recording format.");
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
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
    visitId = id;
    pendingAudio = null;
    history.replaceState(null, "", location.pathname + location.search);
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    audio.hidden = true;
    segments.replaceChildren();
    hint.textContent = "The transcript will appear after you stop recording.";
    const started = performance.now();
    clock.textContent = "00:00";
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

const savedId = location.hash.slice(1);
if (/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(savedId)) {
  visitId = savedId;
  finishVisit();
}
