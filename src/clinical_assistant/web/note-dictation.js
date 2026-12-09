"use strict";

let dictationPhase = "idle";
let dictationSession = null;

function cancelDictation() {
  const session = dictationSession;
  dictationSession = null;
  dictationPhase = "idle";
  if (!session) return;
  session.controller.abort();
  if (session.capture && session.capture.state !== "inactive") session.capture.stop();
  session.stream?.getTracks().forEach(track => track.stop());
}

function currentDictation(session) {
  return dictationSession === session && session.visit === draftVisit && session.provider === provider &&
    session.revision === draftData?.draft?.revision && session.version === draftData?.transcript_version;
}

async function transcribeDictation(session) {
  if (!currentDictation(session)) return;
  dictationPhase = "transcribing";
  reviewStatus.textContent = "Transcribing your feedback on this computer…";
  draftControls();
  try {
    const query = session.provider === "earlier" ? "" : "?provider=" + session.provider;
    const url = "/api/visits/" + session.visit + "/draft-note/dictation" + query;
    const response = await fetchResponse(url, { method: "POST", signal: session.controller.signal,
      headers: { "Content-Type": session.blob.type }, body: session.blob });
    const data = await response.json();
    if (!currentDictation(session)) return;
    if (!data.text?.trim()) throw new Error("No words were recognized. Discard this recording and try again, or type your feedback.");
    cancelDictation();
    await sendReviewFeedback(data.text);
  } catch (error) {
    if (!currentDictation(session)) return;
    dictationPhase = "retry";
    reviewStatus.textContent = error.message;
  } finally {
    draftControls();
  }
}

async function startDictation() {
  const visit = draftVisit;
  const model = provider;
  if (!await saveInlineEdits() || draftVisit !== visit || model !== provider) return;
  const session = { visit, provider: model, revision: draftData.draft.revision, version: draftData.transcript_version,
    controller: new AbortController() };
  dictationSession = session;
  dictationPhase = "permission";
  reviewStatus.textContent = "Waiting for microphone access…";
  audio.pause();
  draftControls();
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      throw new Error("Microphone recording requires a supported browser on localhost or HTTPS.");
    }
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw new Error("This browser cannot record a supported audio format.");
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (!currentDictation(session)) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    session.stream = stream;
    const capture = new MediaRecorder(stream, { mimeType });
    session.capture = capture;
    const chunks = [];
    capture.ondataavailable = event => {
      if (event.data.size) chunks.push(event.data);
    };
    capture.onerror = () => {
      if (!currentDictation(session)) return;
      cancelDictation();
      reviewStatus.textContent = "The microphone was interrupted. Record the correction again or type your feedback.";
      draftControls();
    };
    capture.onstop = () => {
      stream.getTracks().forEach(track => track.stop());
      session.stream = null;
      if (!currentDictation(session)) return;
      if (!chunks.length) {
        cancelDictation();
        reviewStatus.textContent = "The microphone captured no audio. Try again or type your feedback.";
        draftControls();
        return;
      }
      session.blob = new Blob(chunks, { type: capture.mimeType || mimeType });
      transcribeDictation(session);
    };
    capture.start(500);
    dictationPhase = "recording";
    reviewStatus.textContent = "Listening to your correction. Tap Stop and update note when you finish.";
    draftControls();
  } catch (error) {
    if (!currentDictation(session)) return;
    cancelDictation();
    reviewStatus.textContent = error.name === "NotAllowedError"
      ? "Allow microphone access in your browser or choose Type feedback." : error.message + " You can also type your feedback.";
    draftControls();
  }
}

dictateButton.addEventListener("click", () => {
  if (dictationPhase === "recording") {
    dictationPhase = "stopping";
    dictationSession.capture.stop();
    draftControls();
  } else if (dictationPhase === "retry") {
    transcribeDictation(dictationSession);
  } else if (dictationPhase === "idle") {
    startDictation();
  }
});
discardDictation.addEventListener("click", () => {
  cancelDictation();
  reviewStatus.textContent = "Recording discarded.";
  draftControls();
});
window.addEventListener("pagehide", () => {
  cancelDictation();
  correctionKey.value = "";
  keyInput.value = "";
});
