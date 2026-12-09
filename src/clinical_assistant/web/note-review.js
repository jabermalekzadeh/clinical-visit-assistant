"use strict";

const noteReviewPanel = document.querySelector("#note-review");
const reviewComposer = document.querySelector("#review-composer");
const reviewToolbar = document.querySelector("#review-toolbar");
const reviewStatus = document.querySelector("#review-status");
const feedbackForm = document.querySelector("#feedback-form");
const feedbackText = document.querySelector("#feedback-text");
const typedFeedback = document.querySelector("#typed-feedback");
const correctionKey = document.querySelector("#correction-key");
const dictateButton = document.querySelector("#dictate-feedback");
const undoButton = document.querySelector("#undo-feedback");
const discardDictation = document.querySelector("#discard-dictation");
const latestExchange = document.querySelector("#latest-exchange");
const reviewHistory = document.querySelector("#review-history");
const sourceConfirmation = document.querySelector("#source-confirmation");
const confirmWording = document.querySelector("#confirm-wording");
const discardWording = document.querySelector("#discard-wording");
const preview = document.querySelector("#correction-preview");
const acceptCorrection = document.querySelector("#accept-correction");
const discardCorrection = document.querySelector("#discard-correction");
const signatureForm = document.querySelector("#signature-form");
const signerName = document.querySelector("#signer-name");
let retryReview = null;

function appendPointSources(container, point) {
  for (const warning of point.warnings) {
    const text = document.createElement("p");
    text.className = "draft-warning";
    text.textContent = warning;
    container.append(text);
  }
  if (point.evidence.length) container.append(sourceList("Sources", point.evidence));
  const confirmed = point.review_confirmation;
  if (confirmed) {
    const box = document.createElement("div");
    box.className = "confirmed-finding";
    const label = document.createElement("strong");
    const matches = point.text === confirmed.text && point.section === confirmed.section;
    label.textContent = matches ? "Confirmed by the clinician during review" : "Earlier wording confirmed by the clinician";
    box.append(label);
    if (!matches) {
      const detail = document.createElement("p");
      detail.textContent = "“" + confirmed.text + "”";
      box.append(detail);
    }
    if (confirmed.context.length) box.append(sourceList("Visit context at confirmation", confirmed.context));
    container.append(box);
  }
  for (const fact of point.clarifications || []) {
    if (confirmed?.text === fact) continue;
    const label = document.createElement("strong");
    label.textContent = "Clinician clarification";
    const quote = document.createElement("p");
    quote.className = "draft-source";
    quote.append(label, document.createTextNode("“" + fact + "”"));
    container.append(quote);
  }
}

function resetReview() {
  cancelDictation();
  retryReview = null;
  feedbackForm.reset();
  signatureForm.reset();
  correctionKey.value = "";
  typedFeedback.open = false;
  reviewHistory.open = false;
  noteReviewPanel.hidden = reviewComposer.hidden = reviewToolbar.hidden = true;
  sourceConfirmation.hidden = true;
  reviewStatus.textContent = "";
  latestExchange.replaceChildren();
}

function showExchange(turn, titles) {
  const box = document.createElement("div");
  box.className = "review-exchange";
  for (const [label, words] of [["You", turn.doctor], ["Note assistant", turn.reply]]) {
    const line = document.createElement("p");
    const author = document.createElement("strong");
    author.textContent = label;
    line.append(author, document.createTextNode(words));
    box.append(line);
  }
  if (turn.changes.length) {
    const summary = document.createElement("p");
    summary.className = "changed-sections";
    const sections = new Set();
    for (const {before, after} of turn.changes) {
      if (before) sections.add(titles[before.section]);
      if (after) sections.add(titles[after.section]);
    }
    summary.textContent = (turn.undone ? "Undone · " : "Changed · ") + [...sections].join(", ");
    box.append(summary);
    const previous = turn.changes.filter(c => c.before);
    if (previous.length) {
      const details = document.createElement("details");
      const heading = document.createElement("summary");
      heading.textContent = "Previous wording";
      details.append(heading);
      for (const {before} of previous) {
        const line = document.createElement("p");
        line.textContent = titles[before.section] + " · " + before.text;
        details.append(line);
      }
      box.append(details);
    }
  }
  if (!draftData?.draft?.pending_review && turn.reply.startsWith("The proposed wording conflicts with its sources.")) {
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "text-button retry-feedback";
    retry.textContent = "Review this request again";
    retry.addEventListener("click", () => sendReviewFeedback(turn.doctor));
    box.append(retry);
  }
  return box;
}

function renderConfirmation(pending, titles) {
  sourceConfirmation.hidden = !pending;
  const list = document.querySelector("#confirmation-changes");
  list.replaceChildren();
  for (const change of pending?.changes || []) {
    const box = document.createElement("div");
    box.className = "proposed-change";
    const section = document.createElement("h4");
    section.textContent = titles[(change.after || change.before).section];
    const wording = document.createElement("p");
    wording.className = "proposed-wording";
    wording.textContent = change.after ? change.after.text : "Remove this entry · " + change.before.text;
    box.append(section, wording);
    if (change.warning) {
      const why = document.createElement("p");
      why.textContent = change.warning;
      box.append(why);
      if (change.context.length) {
        const evidence = sourceList("Related visit transcript", change.context);
        evidence.open = true;
        box.append(evidence);
      }
    }
    if (change.before && change.after) {
      const previous = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Current wording in " + titles[change.before.section];
      previous.append(summary, document.createTextNode(change.before.text));
      box.append(previous);
    }
    list.append(box);
  }
}

function renderReview(note, titles) {
  const proposal = note.proposal;
  reviewComposer.hidden = reviewToolbar.hidden = Boolean(proposal);
  preview.hidden = !proposal;
  signatureForm.hidden = Boolean(proposal);
  renderConfirmation(note.pending_review, titles);
  if (proposal) {
    const current = note.items.find(p => p.id === proposal.target_id);
    document.querySelector("#proposal-request").textContent = titles[proposal.point.section] + " · " + proposal.instruction;
    document.querySelector("#proposal-before").textContent = current?.text || "New entry";
    document.querySelector("#proposal-after").textContent = proposal.point.text;
    const sources = document.querySelector("#proposal-evidence");
    sources.replaceChildren();
    appendPointSources(sources, proposal.point);
    return;
  }
  const turns = note.conversation || [];
  const previous = document.querySelector("#review-messages");
  latestExchange.replaceChildren();
  previous.replaceChildren();
  if (turns.length) latestExchange.append(showExchange(turns.at(-1), titles));
  for (const turn of turns.slice(0, -1)) previous.append(showExchange(turn, titles));
  reviewHistory.hidden = turns.length < 2;
}

function updateReviewControls() {
  const note = draftData?.draft;
  updateVisitButtons();
  if (!note || note.status === "signed") return;
  const needsKey = provider === "openai" && !draftData.server_has_openai_key;
  document.querySelector("#correction-cloud").hidden = provider !== "openai";
  document.querySelector("#correction-key-label").hidden = !needsKey;
  correctionKey.disabled = draftBusy || !needsKey;
  const stale = note.source_version !== draftData.transcript_version;
  const blocked = draftBusy || stale || !backendReady || visitCaptureState === "busy" || visitCaptureState === "recording";
  const capturing = dictationPhase !== "idle";
  const writing = Boolean(feedbackText.value.trim());
  const pending = Boolean(note.pending_review);
  dictateButton.disabled = blocked || Boolean(note.proposal) ||
    !["idle", "recording", "retry"].includes(dictationPhase) || (writing && !capturing);
  dictateButton.setAttribute("aria-pressed", String(dictationPhase === "recording"));
  document.querySelector("#dictate-label").textContent = ({
    recording: "Stop and update note", permission: "Opening microphone…", stopping: "Finishing recording…",
    transcribing: "Transcribing…", retry: "Retry transcription"
  })[dictationPhase] || (draftBusy && retryReview ? "Reviewing…" : pending ? "Dictate reply" : "Dictate correction");
  document.querySelector("#dictation-help").textContent = pending
    ? "Read the proposed wording below, then confirm it or tell the assistant what to change."
    : "Tap the microphone, describe your changes, then tap again to update the draft.";
  discardDictation.hidden = !capturing;
  undoButton.hidden = pending || !note.can_undo;
  undoButton.disabled = blocked || capturing || writing || Object.keys(draftChanges()).length > 0;
  feedbackText.disabled = blocked || capturing;
  feedbackForm.querySelector("button").disabled = feedbackText.disabled || !writing;
  acceptCorrection.disabled = blocked;
  discardCorrection.disabled = draftBusy;
  confirmWording.disabled = blocked || capturing || writing;
  discardWording.disabled = draftBusy || capturing || writing;
  for (const button of reviewComposer.querySelectorAll(".retry-feedback")) button.disabled = blocked || capturing || writing;
  signerName.disabled = draftBusy || capturing;
  signatureForm.querySelector("button").disabled = blocked || capturing || writing || pending || Boolean(note.proposal) || !note.items.length;
  document.querySelector("#signature-help").textContent = pending ? "Confirm or discard the proposed wording before signing." : stale
    ? "Review the changed transcript and update or save the draft first."
    : writing || capturing ? "Finish or clear your feedback before signing."
    : "Signing makes the wording you see here the final, read-only note for this visit.";
}

function reviewedVersion() {
  return { revision: draftData.draft.revision, transcript_version: draftData.transcript_version };
}

function finishReviewAction(action, body) {
  if (action === "/feedback") {
    retryReview = null;
    feedbackText.value = "";
    typedFeedback.open = false;
    reviewStatus.textContent = "";
  } else if (action === "/undo") {
    reviewStatus.textContent = "";
  } else if (action === "/corrections/decision") {
    reviewStatus.textContent = body.decision === "accept" ? "Correction accepted." : "Correction discarded.";
  }
}

async function saveInlineEdits() {
  const changes = draftChanges();
  if (!Object.keys(changes).length) return true;
  return requestDraft("PUT", { ...reviewedVersion(), changes });
}

async function sendReviewFeedback(words) {
  const message = words.trim();
  if (!message || draftBusy || !draftData?.draft || draftData.draft.status === "signed") return;
  const visit = draftVisit;
  const model = provider;
  feedbackText.value = message;
  if (message.length > 4000) {
    typedFeedback.open = true;
    reviewStatus.textContent = "Shorten this message to 4,000 characters, then send it.";
    draftControls();
    return;
  }
  const confirmationId = draftData.draft.pending_review?.id || null;
  if (!confirmationId && provider === "openai" && !draftData.server_has_openai_key && !correctionKey.value.trim()) {
    typedFeedback.open = true;
    reviewStatus.textContent = "Your feedback is ready. Enter your OpenAI key above and choose Send feedback.";
    correctionKey.focus();
    draftControls();
    return;
  }
  const saved = await saveInlineEdits();
  if (visit !== draftVisit || model !== provider) return;
  if (!saved) {
    typedFeedback.open = true;
    return;
  }
  const version = reviewedVersion();
  if (!retryReview || retryReview.message !== message || retryReview.revision !== version.revision ||
      retryReview.transcript_version !== version.transcript_version || retryReview.confirmation_id !== confirmationId) {
    retryReview = { ...version, message_id: crypto.randomUUID(), message, confirmation_id: confirmationId };
  }
  const body = { ...retryReview };
  if (model === "openai" && correctionKey.value.trim()) body.api_key = correctionKey.value.trim();
  reviewStatus.textContent = confirmationId ? "Processing your response…" :
    "Reviewing your feedback with " + providerNames[model === "earlier" ? "llama" : model] + "…";
  const ok = await requestDraft("POST", body, "/feedback");
  if (!ok && visit === draftVisit && model === provider) typedFeedback.open = true;
}

feedbackText.addEventListener("input", updateReviewControls);
feedbackForm.addEventListener("submit", event => {
  event.preventDefault();
  sendReviewFeedback(feedbackText.value);
});
undoButton.addEventListener("click", () => requestDraft("POST", reviewedVersion(), "/undo"));
confirmWording.addEventListener("click", () => sendReviewFeedback("Confirm the proposed wording."));
discardWording.addEventListener("click", () => sendReviewFeedback("Discard the proposed wording."));
function decideCorrection(decision) {
  requestDraft("POST", { ...reviewedVersion(), proposal_id: draftData.draft.proposal.id, decision }, "/corrections/decision");
}
acceptCorrection.addEventListener("click", () => decideCorrection("accept"));
discardCorrection.addEventListener("click", () => decideCorrection("discard"));
signatureForm.addEventListener("submit", async event => {
  event.preventDefault();
  const signer = signerName.value.trim();
  if (!signer || !await saveInlineEdits()) return;
  await requestDraft("POST", { ...reviewedVersion(), signer }, "/sign");
});
