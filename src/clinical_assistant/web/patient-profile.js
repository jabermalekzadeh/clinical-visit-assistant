"use strict";

const profilePanel = document.querySelector("#patient-profile");
const profileSections = document.querySelector("#profile-sections");
const profileByline = document.querySelector("#profile-byline");
const profileStatus = document.querySelector("#profile-status");
const profileReload = document.querySelector("#profile-reload");
const profileBuilder = document.querySelector("#profile-builder");
const profileModel = document.querySelector("#profile-model");
const profileKey = document.querySelector("#profile-key");
const profileKeyRow = document.querySelector("#profile-key-row");
const profileGenerate = document.querySelector("#profile-generate");
const profileReview = document.querySelector("#profile-review");
const profileChangeModel = document.querySelector("#profile-change-model");
const profileClose = document.querySelector("#profile-close");
const profileForm = document.querySelector("#profile-approval");
const profileSigner = document.querySelector("#profile-signer");
const profileSave = document.querySelector("#profile-save");
const profileEdits = new Map();
const profilePending = new Map();
let profilePatient = "";
let profileData = null;
let profileRequest = 0;
let choosingProfileModel = false;

function profileDate(value) {
  return new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function newProfileEdit(draft) {
  return { id: draft.id, revision: draft.revision, record: draft, items: structuredClone(draft.items), signer: "", dirty: false };
}

function profileControls() {
  const data = profileData;
  const edit = data && profileEdits.get(profilePatient);
  const busy = profilePending.has(profilePatient);
  const latest = data?.draft || data?.approved;
  const fresh = latest && latest.source_version === data.source_version;
  const canReplace = fresh && data.draft?.revision === 1 && !edit;
  profileChangeModel.hidden = !canReplace;
  profileChangeModel.disabled = busy;
  profileChangeModel.textContent = choosingProfileModel ? "Cancel model change" : "Change draft model";
  profileBuilder.hidden = !data?.visit_count || Boolean(edit) || (fresh && !(canReplace && choosingProfileModel));
  const cloud = profileModel.value === "openai";
  document.querySelector("#profile-cloud").hidden = !cloud;
  profileKeyRow.hidden = !cloud || Boolean(data?.server_has_openai_key);
  profileKey.required = !profileBuilder.hidden && !profileKeyRow.hidden;
  profileModel.disabled = profileKey.disabled = busy;
  profileGenerate.disabled = busy || (canReplace && choosingProfileModel && data.draft.provider === profileModel.value);
  profileGenerate.textContent = canReplace ? "Replace unedited draft" : latest ? "Update profile draft" : "Generate profile draft";
  profileReview.hidden = !data?.draft || Boolean(edit);
  profileReview.disabled = busy;
  profileReview.textContent = data?.approved ? "Review updated draft" : "Review draft";
  profileForm.hidden = profileClose.hidden = !edit;
  profileClose.textContent = edit?.dirty ? "Discard unsaved edits" : "Close review";
  profileSigner.disabled = profileClose.disabled = busy;
  const currentEdit = edit && edit.id === data.draft?.id && edit.revision === data.draft.revision;
  profileSave.disabled = busy || !currentEdit || !edit.dirty;
  profileForm.querySelector("button[type=submit]").disabled = busy || !currentEdit || !fresh || !edit.items.some(p => p.text.trim());
}

function markProfileEdit(edit) {
  edit.dirty = true;
  profileControls();
}

function profileSourceLinks(item, sources) {
  const refs = document.createElement("div");
  refs.className = "profile-sources";
  for (const id of item.source_ids) {
    const source = sources.get(id);
    if (!source) continue;
    const link = document.createElement("a");
    link.href = "?view=signed#" + source.visit_id;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "Visit · " + profileDate(source.visited_at);
    link.title = source.text;
    refs.append(link);
    if (item.text !== source.text) {
      const quotation = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Signed wording";
      const words = document.createElement("p");
      words.textContent = source.text;
      quotation.append(summary, words);
      refs.append(quotation);
    }
  }
  return refs;
}

function entryRow(item, title, index, sources, edit) {
  const row = document.createElement("div");
  row.className = "profile-entry";
  if (edit) {
    const input = document.createElement("textarea");
    input.rows = 2;
    input.maxLength = 8000;
    input.value = item.text;
    input.disabled = profilePending.has(profilePatient);
    input.setAttribute("aria-label", title + ", profile entry " + (index + 1));
    input.addEventListener("input", () => { item.text = input.value; markProfileEdit(edit); });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "text-button";
    remove.textContent = "Remove entry";
    remove.disabled = input.disabled;
    remove.setAttribute("aria-label", "Remove " + title + " entry " + (index + 1));
    remove.addEventListener("click", () => {
      edit.items.splice(edit.items.indexOf(item), 1);
      markProfileEdit(edit);
      renderPatientProfile();
    });
    row.append(input, remove);
  } else {
    const text = document.createElement("p");
    text.textContent = item.text;
    row.append(text);
  }
  row.append(profileSourceLinks(item, sources));
  return row;
}

function sourcePicker(section, title, sources, edit) {
  const select = document.createElement("select");
  select.setAttribute("aria-label", "Add a signed passage to " + title);
  select.add(new Option("Add from a signed note…", ""));
  for (const source of sources.values()) {
    select.add(new Option(profileDate(source.visited_at) + " · " + source.text, source.id));
  }
  select.disabled = profilePending.has(profilePatient);
  select.addEventListener("change", () => {
    const s = sources.get(select.value);
    if (!s) return;
    edit.items.push({ section, text: s.text, source_ids: [s.id] });
    markProfileEdit(edit);
    renderPatientProfile();
  });
  return select;
}

function renderPatientProfile() {
  const data = profileData;
  const edit = profileEdits.get(profilePatient);
  const record = edit?.record || data?.approved || data?.draft;
  profilePanel.hidden = !profilePatient;
  profileSections.replaceChildren();
  profileControls();
  if (!data) {
    profileByline.textContent = "";
    return;
  }
  if (!record) {
    profileByline.textContent = data.visit_count ? "Create a profile from this patient's signed visits."
      : "A profile can be drafted after the first visit note is signed.";
    return;
  }
  const outdated = record.source_version !== data.source_version;
  profileByline.textContent = record.approved_at
    ? "Approved by " + record.approved_by + " · " + profileDate(record.approved_at)
    : "Draft · " + (record.provider === "openai" ? "OpenAI" : "Llama") + " · Awaiting clinician approval";
  if (outdated) profileByline.textContent += " · New signed information is available.";
  if (edit) profileSigner.value = edit.signer;
  const items = edit?.items || record.items;
  const sources = new Map(record.sources.map(s => [s.id, s]));
  for (const [section, title] of Object.entries(data.sections)) {
    const group = document.createElement("section");
    group.className = "profile-section";
    const heading = document.createElement("h4");
    heading.textContent = title;
    group.append(heading);
    const entries = items.filter(item => item.section === section);
    entries.forEach((item, index) => group.append(entryRow(item, title, index, sources, edit)));
    if (!entries.length) {
      const empty = document.createElement("p");
      empty.className = "draft-empty";
      empty.textContent = "Not documented in this profile.";
      group.append(empty);
    }
    if (edit) group.append(sourcePicker(section, title, sources, edit));
    profileSections.append(group);
  }
}

async function loadPatientProfile(id) {
  const ticket = ++profileRequest;
  if (profilePatient !== id) {
    profilePatient = id;
    profileData = null;
    choosingProfileModel = false;
    profileKey.value = profileSigner.value = "";
    profileStatus.textContent = "";
    profileReload.hidden = true;
    renderPatientProfile();
  }
  if (!id) return;
  if (profilePending.has(id)) {
    profileStatus.textContent = profilePending.get(id);
    return;
  }
  if (!profileData) profileStatus.textContent = "Loading profile…";
  try {
    const data = await fetchResponse("/api/patients/" + id + "/profile", {}, true);
    if (ticket !== profileRequest) return;
    const edit = profileEdits.get(id);
    const conflict = edit && (edit.id !== data.draft?.id || edit.revision !== data.draft?.revision);
    if (conflict && !edit.dirty) profileEdits.delete(id);
    profileData = data;
    profileStatus.textContent = conflict && edit.dirty ? "A newer profile is available. Discard unsaved edits to open it." : "";
    profileReload.hidden = true;
    renderPatientProfile();
  } catch (error) {
    if (ticket !== profileRequest) return;
    profileStatus.textContent = "Could not load the patient profile. " + error.message;
    profileReload.hidden = false;
  }
}

async function writePatientProfile(action, method, body, progress) {
  const id = profilePatient;
  if (!id || profilePending.has(id)) return;
  ++profileRequest;
  profilePending.set(id, progress);
  profileStatus.textContent = progress;
  profileReload.hidden = true;
  renderPatientProfile();
  try {
    const data = await fetchResponse("/api/patients/" + id + "/profile/" + action, {
      method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    }, true);
    profileEdits.delete(id);
    if (data.draft && method === "POST" && action.startsWith("draft")) {
      profileEdits.set(id, newProfileEdit(data.draft));
    }
    if (id !== profilePatient) return;
    profileData = data;
    choosingProfileModel = false;
    profileStatus.textContent = method === "PUT" ? "Draft edits saved." : "";
    profileSigner.value = "";
  } catch (error) {
    if (id !== profilePatient) return;
    profileStatus.textContent = error.message;
    profileReload.hidden = false;
  } finally {
    profilePending.delete(id);
    if (id === profilePatient) renderPatientProfile();
  }
}

profileModel.addEventListener("change", () => { profileKey.value = ""; profileControls(); });
profileChangeModel.addEventListener("click", () => {
  choosingProfileModel = !choosingProfileModel;
  if (choosingProfileModel) profileModel.value = profileData.draft.provider === "llama" ? "openai" : "llama";
  profileKey.value = "";
  profileControls();
});
profileGenerate.addEventListener("click", () => {
  if (profileKey.required && !profileKey.reportValidity()) return;
  const body = profileModel.value === "openai" && profileKey.value ? { api_key: profileKey.value } : {};
  if (choosingProfileModel && profileData.draft) body.replace_draft_id = profileData.draft.id;
  profileKey.value = "";
  writePatientProfile("draft?provider=" + profileModel.value, "POST", body, "Drafting from signed visit notes…");
});
profileReview.addEventListener("click", () => {
  profileKey.value = "";
  choosingProfileModel = false;
  profileEdits.set(profilePatient, newProfileEdit(profileData.draft));
  renderPatientProfile();
});
profileClose.addEventListener("click", () => {
  profileEdits.delete(profilePatient);
  profileSigner.value = "";
  renderPatientProfile();
  loadPatientProfile(profilePatient);
});
profileSigner.addEventListener("input", () => {
  const edit = profileEdits.get(profilePatient);
  if (edit) edit.signer = profileSigner.value;
});
function submitProfile(approve) {
  const edit = profileEdits.get(profilePatient);
  if (!edit) return;
  const body = { draft_id: edit.id, revision: edit.revision, items: edit.items.filter(p => p.text.trim()) };
  if (approve) body.signer = edit.signer.trim();
  writePatientProfile(approve ? "approve" : "draft", approve ? "POST" : "PUT", body,
    approve ? "Approving the reviewed profile…" : "Saving draft edits…");
}
profileForm.addEventListener("submit", e => {
  e.preventDefault();
  if (!profileSigner.value.trim()) { profileSigner.value = ""; profileSigner.reportValidity(); return; }
  submitProfile(true);
});
profileSave.addEventListener("click", () => submitProfile(false));
profileReload.addEventListener("click", () => loadPatientProfile(profilePatient));
