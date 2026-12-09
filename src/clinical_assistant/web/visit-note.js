"use strict";

const draftButton = document.querySelector("#note-action");
const draftPanel = document.querySelector("#draft-panel");
const draftStatus = document.querySelector("#draft-status");
const draftSections = document.querySelector("#draft-sections");
const saveDraft = document.querySelector("#save-draft");
const modelSelect = document.querySelector("#note-model");
const modelHelp = document.querySelector("#model-help");
const modelName = document.querySelector("#draft-model-name");
const keyRow = document.querySelector("#openai-key-row");
const keyInput = document.querySelector("#openai-key");
const providerNames = { llama: "Llama", openai: "OpenAI", earlier: "Earlier" };
const narrativeTitles = { reason: "Reason for visit", history: "History of the present problem",
  examination: "Examination", assessment: "Assessment", plan: "Plan" };
const earlierTitles = { reported: "Reported symptoms and history", findings: "Documented findings", plan: "Plan discussed" };
const requestedModel = new URLSearchParams(location.search).get("provider");
if (["llama", "openai"].includes(requestedModel)) modelSelect.value = requestedModel;
let provider = modelSelect.value;
let draftVisit = null;
let draftRequest = 0;
let draftData = null;
let canGenerate = false;
let draftBusy = false;
let backendReady = false;
let focusSignedNote = new URLSearchParams(location.search).get("view") === "signed";
const draftInputs = new Map();
const pendingEdits = new Map();

function draftChanges() {
  const changes = {};
  for (const point of draftData?.draft?.items || []) {
    const input = draftInputs.get(point.id);
    if (input && input.value !== point.text) changes[point.id] = input.value;
  }
  return changes;
}

function rememberEdits() {
  const note = draftData?.draft;
  if (!note) return;
  pendingEdits.set(provider, { revision: note.revision, version: draftData.transcript_version, changes: draftChanges() });
}

function needsGeneration() {
  const note = draftData?.draft;
  return !note || (note.status !== "signed" && !note.proposal && !note.pending_review && note.stale && !note.edited && !Object.keys(draftChanges()).length);
}

function draftControls() {
  const note = draftData?.draft;
  const label = providerNames[provider];
  const signed = note?.status === "signed";
  const busy = draftBusy || dictationPhase !== "idle";
  modelSelect.disabled = busy || signed;
  modelHelp.textContent = { llama: "Llama drafts the note on this computer.",
    openai: "Generate OpenAI draft sends the labeled transcript text to OpenAI. Audio and voice samples stay on this computer.",
    earlier: "This is the saved draft from the earlier recorder." }[provider];
  keyRow.hidden = !(provider === "openai" && backendReady && canGenerate && needsGeneration() && !draftData?.server_has_openai_key);
  keyInput.required = !keyRow.hidden;
  keyInput.disabled = draftBusy || keyRow.hidden;
  draftButton.hidden = !draftVisit || (backendReady && !canGenerate && !note);
  draftButton.disabled = busy;
  if (!backendReady) {
    draftButton.textContent = draftBusy ? "Connecting to recorder…" : "Reconnect to recorder";
  } else {
    draftButton.textContent = signed ? "View signed note" : provider === "earlier" ? "View earlier draft" :
      needsGeneration() ? (note ? "Update " : "Generate ") + label + " draft" : "View " + label + " draft";
  }
  saveDraft.hidden = !note || signed || Boolean(note.proposal || note.pending_review);
  const transcriptChanged = note && note.source_version !== draftData.transcript_version;
  saveDraft.disabled = busy || (!transcriptChanged && !Object.keys(draftChanges()).length);
  for (const input of draftInputs.values()) {
    input.disabled = draftBusy;
    input.readOnly = signed || Boolean(note?.proposal || note?.pending_review) || dictationPhase !== "idle";
  }
  updateReviewControls();
}

function sourceList(label, sources) {
  const details = document.createElement("details");
  details.className = "draft-citations";
  const summary = document.createElement("summary");
  summary.textContent = label + " (" + sources.length + ")";
  details.append(summary);
  for (const source of sources) {
    const row = document.createElement("div");
    row.className = "draft-source";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "timestamp";
    button.textContent = timeLabel(source.start, true) + " – " + timeLabel(source.end, true);
    button.setAttribute("aria-label", "Play source from " + timeLabel(source.start, true));
    button.addEventListener("click", () => playClip(source.start, source.end));
    const quotation = document.createElement("span");
    quotation.textContent = (speakerNames[source.speaker] || speakerNames.unknown) + " · “" + source.text + "”";
    row.append(button, quotation);
    details.append(row);
  }
  return details;
}

function displayDraft(data, unsaved = {}) {
  draftData = data;
  draftInputs.clear();
  draftSections.replaceChildren();
  const note = data.draft;
  const signed = note?.status === "signed";
  if (!note || signed) resetReview();
  document.querySelector("#draft-title").textContent = signed ? "Signed visit note" : "Draft visit note";
  noteReviewPanel.hidden = !note || signed;
  draftPanel.hidden = !draftVisit;
  modelName.hidden = !note;
  modelName.textContent = note ? (provider === "earlier" ? "Earlier draft" : providerNames[provider]) + " · " + note.model : "";
  if (!note) {
    draftStatus.textContent = canGenerate ? "Generate a draft for this model using the saved transcript." :
      "Identify the speakers before generating a draft.";
    draftControls();
    return;
  }
  const titles = provider === "earlier" ? earlierTitles : narrativeTitles;
  const changed = new Set((note.conversation?.at(-1)?.changes || []).map(c => c.after?.id));
  const messages = [];
  if (signed) {
    messages.push("Signed by " + note.signed_by + " on " + new Date(note.signed_at).toLocaleString() + ".");
  } else if (note.proposal) {
    messages.push("A proposed correction is ready for your review.");
  } else if (note.pending_review) {
    messages.push(note.source_version === data.transcript_version ? "Review the proposed wording before applying it to the draft."
      : "The transcript has changed. Discard this proposal and review the current transcript.");
  } else if (note.stale && !note.edited && !Object.keys(unsaved).length && provider !== "earlier") {
    messages.push("An update is available. Select Update " + providerNames[provider] + " draft to use the saved transcript.");
  } else if (note.stale) {
    messages.push("The transcript has changed. Check the cited words before saving.");
  } else if (note.review_sections?.length) {
    const names = new Intl.ListFormat("en").format(note.review_sections.map(section => titles[section]));
    messages.push(providerNames[provider] + " returned a draft. Check the wording under " + names + ".");
  } else {
    messages.push("Review the draft and expand Sources to check the original words.");
  }
  if (data.unassigned) messages.push(data.unassigned === 1 ? "One unlabeled turn was excluded." :
    data.unassigned + " unlabeled turns were excluded.");
  draftStatus.textContent = messages.join(" ");
  for (const [section, title] of Object.entries(titles)) {
    const group = document.createElement("section");
    const heading = document.createElement("h3");
    heading.textContent = title;
    group.append(heading);
    const points = note.items.filter(item => item.section === section);
    if (!points.length) {
      const empty = document.createElement("p");
      empty.className = "draft-empty";
      empty.textContent = note.review_sections?.includes(section) ? "No verified entry. Review the transcript." : "Not documented.";
      group.append(empty);
    }
    if (points.length && note.review_sections?.includes(section)) {
      const review = document.createElement("p");
      review.className = "draft-warning";
      review.textContent = "Some suggested wording could not be verified against the transcript.";
      group.append(review);
    }
    const reviewSources = note.review_evidence?.[section];
    if (reviewSources?.length) group.append(sourceList("Patient statements to review", reviewSources));
    for (const [index, point] of points.entries()) {
      const block = document.createElement("div");
      block.className = "draft-point";
      if (changed.has(point.id)) {
        block.classList.add("recent-change");
        const label = document.createElement("span");
        label.className = "change-label";
        label.textContent = "Updated";
        block.append(label);
      }
      const input = document.createElement("textarea");
      input.rows = Math.max(2, Math.min(7, Math.ceil(point.text.length / 85)));
      input.setAttribute("aria-label", title + ", point " + (index + 1));
      input.value = Object.hasOwn(unsaved, point.id) ? unsaved[point.id] : point.text;
      input.addEventListener("input", draftControls);
      draftInputs.set(point.id, input);
      block.append(input);
      appendPointSources(block, point);
      group.append(block);
    }
    draftSections.append(group);
  }
  if (!signed) renderReview(note, titles);
  draftControls();
}

async function requestDraft(method, body, action = "") {
  const ticket = ++draftRequest;
  const endpoint = "/api/visits/" + draftVisit + "/draft-note" + action + (provider === "earlier" ? "" : "?provider=" + provider);
  draftBusy = true;
  draftControls();
  try {
    const options = { method };
    if (body) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
    }
    const data = await fetchResponse(endpoint, options, true);
    if (ticket !== draftRequest) return false;
    const signed = data.draft?.status === "signed";
    if (!Object.hasOwn(data, "server_has_openai_key") || (data.draft && !signed && provider !== "earlier" && data.draft.provider !== provider)) {
      backendReady = false;
      throw new Error("Restart the recorder server to load model selection, then refresh this visit.");
    }
    backendReady = true;
    const earlier = modelSelect.querySelector('option[value="earlier"]');
    if (data.earlier_draft_available && !earlier) modelSelect.add(new Option("Earlier saved draft", "earlier"));
    if (!data.earlier_draft_available && earlier) earlier.remove();
    if (signed) provider = modelSelect.value = data.draft.provider || "earlier";
    const pending = method === "GET" ? pendingEdits.get(provider) : null;
    if (method !== "GET") pendingEdits.delete(provider);
    const restore = !signed && pending && pending.revision === data.draft?.revision && pending.version === data.transcript_version;
    if (action) finishReviewAction(action, body);
    displayDraft(data, restore ? pending.changes : {});
    if (signed && visitPatientId) refreshPatientHistory();
    if (action === "/feedback" && data.draft?.pending_review) document.querySelector("#confirmation-heading").focus();
    if (action === "/sign" || (signed && focusSignedNote)) {
      focusSignedNote = false;
      draftPanel.scrollIntoView({ block: "start" });
    }
    if (method === "PUT") draftStatus.textContent = "Draft edits saved.";
    return true;
  } catch (error) {
    if (ticket !== draftRequest) return false;
    draftPanel.hidden = false;
    if (error instanceof RecorderConnectionError && !action && (method === "GET" || method === "POST")) {
      backendReady = false;
      draftStatus.textContent = "The local recorder connection was lost. Your recording and transcript are saved. " +
        "Once the server is running, select Reconnect to recorder to check for a saved draft.";
    } else {
      draftStatus.textContent = error.message;
    }
    if (action) reviewStatus.textContent = error.message;
    return false;
  } finally {
    if (ticket === draftRequest) {
      draftBusy = false;
      draftControls();
    }
  }
}

function clearDraftView() {
  draftData = null;
  draftInputs.clear();
  draftSections.replaceChildren();
  draftPanel.hidden = true;
  modelName.hidden = true;
  draftStatus.textContent = "";
  resetReview();
  backendReady = false;
}

function openVisitNote(transcript, id = transcript?.visit_id || null) {
  ++draftRequest;
  if (id !== draftVisit || !id) {
    pendingEdits.clear();
    keyInput.value = "";
    if (provider === "earlier") provider = modelSelect.value = "llama";
    modelSelect.querySelector('option[value="earlier"]')?.remove();
    clearDraftView();
  } else rememberEdits();
  draftVisit = id;
  canGenerate = Boolean(transcript?.segments.some(s => s.speaker === "doctor" || s.speaker === "patient"));
  draftBusy = false;
  draftControls();
  if (id) requestDraft("GET");
}

modelSelect.addEventListener("change", () => {
  rememberEdits();
  ++draftRequest;
  provider = modelSelect.value;
  keyInput.value = "";
  clearDraftView();
  draftControls();
  if (draftVisit) requestDraft("GET");
});

draftButton.addEventListener("click", () => {
  if (!backendReady) {
    rememberEdits();
    requestDraft("GET");
    return;
  }
  if (!keyRow.hidden && !keyInput.reportValidity()) return;
  draftPanel.hidden = false;
  draftPanel.scrollIntoView({ block: "start" });
  if (provider !== "earlier" && needsGeneration()) {
    const body = provider === "openai" && keyInput.value ? { api_key: keyInput.value } : {};
    keyInput.value = "";
    draftStatus.textContent = provider === "openai" ? "Generating a draft with OpenAI…" : "Generating a draft with Llama on this computer…";
    requestDraft("POST", body);
  }
});

saveDraft.addEventListener("click", () => {
  requestDraft("PUT", { revision: draftData.draft.revision, transcript_version: draftData.transcript_version,
    changes: draftChanges() });
});
