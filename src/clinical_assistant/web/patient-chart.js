"use strict";

const patientSelect = document.querySelector("#patient-select");
const newPatient = document.querySelector("#new-patient");
const patientForm = document.querySelector("#patient-form");
const patientName = document.querySelector("#patient-name");
const newVisit = document.querySelector("#new-visit");
const linkVisit = document.querySelector("#link-visit");
const chartStatus = document.querySelector("#chart-status");
const retryCharts = document.querySelector("#retry-charts");
const historyStatus = document.querySelector("#history-status");
const historyList = document.querySelector("#patient-history");
const retryHistory = document.querySelector("#retry-history");
let chartsReady = false;
let chartBusy = false;
let visitPatientId = null;
let unassignedVisit = false;
let historyRequest = 0;
let newChartId = null;

function chartLabel(patient) {
  return patient.name + " · Chart " + patient.chart_number;
}

function patientControls() {
  const inProgress = chartBusy || ["busy", "recording"].includes(visitCaptureState) ||
    Boolean(pendingAudio) || draftBusy || dictationPhase !== "idle";
  const locked = !chartsReady || inProgress;
  patientSelect.disabled = locked || Boolean(visitPatientId) || !patientForm.hidden;
  newPatient.disabled = locked || Boolean(visitPatientId);
  patientForm.querySelector("button").disabled = locked;
  patientName.disabled = locked;
  newVisit.hidden = !visitId;
  newVisit.disabled = inProgress;
  linkVisit.hidden = !unassignedVisit;
  linkVisit.disabled = locked || !patientSelect.value || !patientForm.hidden;
  document.querySelector("#draft-patient").textContent = visitPatientId
    ? patientSelect.selectedOptions[0]?.textContent || "" : "This visit has no patient chart.";
}

function canRecordPatient() {
  return chartsReady && !chartBusy && Boolean(patientSelect.value) && patientForm.hidden && !unassignedVisit;
}

function changePatientForm(open) {
  patientForm.hidden = !open;
  newPatient.textContent = open ? "Cancel" : "New patient";
  newPatient.setAttribute("aria-expanded", String(open));
  patientForm.reset();
  newChartId = open ? crypto.randomUUID() : null;
  updateVisitButtons();
  if (open) patientName.focus();
}

function showChartStatus() {
  chartStatus.textContent = unassignedVisit
    ? "This saved visit has no patient chart. Choose its patient, then select Link this visit."
    : patientSelect.options.length === 1 ? "Create your first patient to begin." : "";
  if (!visitId) {
    setState("ready", patientSelect.value ? "Ready to record." : "Choose a patient to start recording.");
  }
}

async function refreshPatientHistory() {
  const ticket = ++historyRequest;
  const id = patientSelect.value;
  setHistoryQuestionContext(unassignedVisit ? "" : id, visitId);
  loadPatientProfile(unassignedVisit ? "" : id);
  historyList.replaceChildren();
  retryHistory.hidden = true;
  if (!id || unassignedVisit) {
    historyStatus.textContent = unassignedVisit ? "Link this visit to see the patient's history."
      : "Choose a patient to see their signed visits.";
    return;
  }
  historyStatus.textContent = "Loading signed visits…";
  try {
    const visits = await fetchResponse("/api/patients/" + id + "/history", {}, true);
    if (ticket !== historyRequest) return;
    historyStatus.textContent = visits.length ? "" : "This patient has no signed visits yet.";
    for (const visit of visits) {
      const row = document.createElement("li");
      const link = document.createElement("a");
      link.href = "?view=signed#" + visit.visit_id;
      link.target = "_blank";
      link.rel = "noopener";
      const date = new Date(visit.visited_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
      link.textContent = date + " · " + (visit.reason || "Signed visit note");
      link.setAttribute("aria-label", "Open signed visit note in a new tab for " + link.textContent);
      const signature = document.createElement("span");
      signature.textContent = "Signed by " + visit.signed_by;
      row.append(link, signature);
      historyList.append(row);
    }
  } catch (error) {
    if (ticket !== historyRequest) return;
    historyStatus.textContent = error.message;
    retryHistory.hidden = false;
  }
}

async function loadPatientCharts() {
  chartBusy = true;
  chartsReady = false;
  chartStatus.textContent = "Loading patient charts…";
  retryCharts.hidden = true;
  updateVisitButtons();
  try {
    const [patients, saved] = await Promise.all([
      fetchResponse("/api/patients", {}, true),
      visitId ? fetchResponse("/api/visits/" + visitId + "/patient", {}, true) : null
    ]);
    const owner = saved?.patient;
    patientSelect.replaceChildren(new Option("Choose a patient", ""));
    if (owner && !patients.some(p => p.id === owner.id)) patients.push(owner);
    for (const patient of patients) patientSelect.add(new Option(chartLabel(patient), patient.id));
    visitPatientId = owner?.id || null;
    unassignedVisit = Boolean(saved && !owner);
    patientSelect.value = visitPatientId || "";
    chartsReady = true;
    showChartStatus();
    refreshPatientHistory();
  } catch (error) {
    chartStatus.textContent = error.message === "Not Found"
      ? "Restart the recorder server with the updated project to load patient charts."
      : "Could not load patient charts. " + error.message;
    retryCharts.hidden = false;
  } finally {
    chartBusy = false;
    updateVisitButtons();
  }
}

newPatient.addEventListener("click", () => changePatientForm(patientForm.hidden));
patientSelect.addEventListener("change", () => {
  showChartStatus();
  updateVisitButtons();
  refreshPatientHistory();
});
retryHistory.addEventListener("click", refreshPatientHistory);
retryCharts.addEventListener("click", loadPatientCharts);

patientForm.addEventListener("submit", async event => {
  event.preventDefault();
  const name = patientName.value.trim();
  if (!name) {
    patientName.value = "";
    patientName.reportValidity();
    return;
  }
  if (chartBusy) return;
  chartBusy = true;
  updateVisitButtons();
  try {
    const patient = await fetchResponse("/api/patients/" + newChartId, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name })
    }, true);
    patientSelect.add(new Option(chartLabel(patient), patient.id));
    patientSelect.value = patient.id;
    changePatientForm(false);
    showChartStatus();
    refreshPatientHistory();
  } catch (error) {
    chartStatus.textContent = error.message;
  } finally {
    chartBusy = false;
    updateVisitButtons();
  }
});

linkVisit.addEventListener("click", async () => {
  const id = patientSelect.value;
  if (!unassignedVisit || !id || chartBusy) return;
  chartBusy = true;
  updateVisitButtons();
  try {
    await fetchResponse("/api/visits/" + visitId + "/patient", {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ patient_id: id })
    });
    visitPatientId = id;
    unassignedVisit = false;
    chartStatus.textContent = "Visit linked to " + patientSelect.selectedOptions[0].textContent + ".";
    refreshPatientHistory();
  } catch (error) {
    // Another tab may have linked this visit while the doctor was choosing a chart.
    await loadPatientCharts();
    chartStatus.textContent = error.message;
  } finally {
    chartBusy = false;
    updateVisitButtons();
  }
});

newVisit.addEventListener("click", () => {
  if (!mayLeaveVisit()) return;
  changePatientForm(false);
  beginVisit(null, inputMode.value, null);
  hint.textContent = "The words and their timestamps will appear here after you stop recording.";
  if (!chartsReady) {
    setState("ready", "Choose a patient to start recording.");
    loadPatientCharts();
    return;
  }
  showChartStatus();
  refreshPatientHistory();
  patientSelect.focus();
});
