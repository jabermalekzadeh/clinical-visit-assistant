"use strict";

const askHistoryButton = document.querySelector("#ask-history");
const questionPanel = document.querySelector("#history-question-panel");
const questionForm = document.querySelector("#history-question-form");
const chartQuestion = document.querySelector("#history-question");
const historyModel = document.querySelector("#history-model");
const historyKey = document.querySelector("#history-key");
const historyAnswer = document.querySelector("#history-answer");
const answerStatus = document.querySelector("#history-answer-status");
const searchNotes = questionForm.querySelector("button[type=submit]");
let questionPatient = "";
let questionVisit = null;
let questionStartedAt = null;
let questionRequest = null;

function historySearchBusy(busy) {
  searchNotes.disabled = historyModel.disabled = chartQuestion.readOnly = busy;
  questionForm.setAttribute("aria-busy", String(busy));
}

function clearHistoryAnswer() {
  answerStatus.textContent = "";
  historyAnswer.replaceChildren();
}

function setHistoryQuestionContext(id, visit, startedAt = null) {
  if (id === questionPatient && visit === questionVisit) return;
  const sameChart = Boolean(id) && id === questionPatient;
  const startingRecording = sameChart && !questionVisit && Boolean(visit);
  questionPatient = id;
  questionVisit = visit;
  questionStartedAt = startedAt;
  askHistoryButton.hidden = !id;
  if (startingRecording) return;
  questionRequest?.abort();
  questionRequest = null;
  historySearchBusy(false);
  chartQuestion.value = historyKey.value = "";
  clearHistoryAnswer();
  if (!sameChart) {
    questionPanel.hidden = true;
    askHistoryButton.setAttribute("aria-expanded", "false");
    historyModel.value = "llama";
    document.querySelector("#history-cloud").hidden = true;
  }
}

askHistoryButton.addEventListener("click", () => {
  questionPanel.hidden = !questionPanel.hidden;
  askHistoryButton.setAttribute("aria-expanded", String(!questionPanel.hidden));
  if (questionPanel.hidden) historyKey.value = "";
  else chartQuestion.focus();
});

historyModel.addEventListener("change", () => {
  clearHistoryAnswer();
  historyKey.value = "";
  document.querySelector("#history-cloud").hidden = historyModel.value !== "openai";
});
chartQuestion.addEventListener("input", clearHistoryAnswer);

function renderHistoryAnswer(result) {
  historyAnswer.replaceChildren();
  if (result.status === "not_documented") {
    answerStatus.textContent = result.answer;
    return;
  }
  const date = profileDate(result.sources[0].visited_at);
  const timelines = { first: "First documented on ", latest: "Most recently documented on ", visit: "At the visit on " };
  answerStatus.textContent = timelines[result.order] ? timelines[result.order] + date + "." : "From the signed visit notes";
  const list = document.createElement("ul");
  for (const source of result.sources) {
    const row = document.createElement("li");
    const words = document.createElement("blockquote");
    words.textContent = source.quote;
    const link = document.createElement("a");
    link.href = "?view=signed#" + source.visit_id;
    link.target = "_blank";
    link.rel = "noopener";
    const section = narrativeTitles[source.section] || earlierTitles[source.section] || "Signed note";
    link.textContent = profileDate(source.visited_at) + " · " + section;
    row.append(words, link);
    list.append(row);
  }
  historyAnswer.append(list);
}

questionForm.addEventListener("submit", async event => {
  event.preventDefault();
  const question = chartQuestion.value.trim();
  if (!questionPatient || questionRequest) return;
  if (!question) {
    chartQuestion.value = "";
    chartQuestion.reportValidity();
    return;
  }
  const controller = new AbortController();
  questionRequest = controller;
  const model = historyModel.value;
  const body = { question, current_visit_id: questionVisit };
  if (questionStartedAt) body.visit_started_at = questionStartedAt;
  if (model === "openai" && historyKey.value) body.api_key = historyKey.value;
  historyKey.value = "";
  historySearchBusy(true);
  historyAnswer.replaceChildren();
  answerStatus.textContent = "Searching earlier signed notes…";
  try {
    const data = await fetchResponse("/api/patients/" + questionPatient + "/history/ask?provider=" + model, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal
    }, true);
    if (questionRequest === controller) renderHistoryAnswer(data);
  } catch (error) {
    if (questionRequest === controller) answerStatus.textContent = error.message;
  } finally {
    if (questionRequest === controller) {
      questionRequest = null;
      historySearchBusy(false);
    }
  }
});
