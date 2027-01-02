// The demo. The small windowed TF-IDF model scores every message in the visitor's browser; nothing
// is sent anywhere. The shop bot picks a prepared answer by keyword -- there is no LLM.
//
// Everything that can fail ends in BLOCK. If the model does not load, every message is blocked and
// the page says so, rather than quietly letting messages through unscored.
import { decideTfidf, scoreTfidf, textWindows } from "./tfidf.mjs";

const el = (id) => document.getElementById(id);
const state = { model: null, examples: null, failed: false, ready: false };

/** Prepared answers. Keyword match, first hit wins, no model and no network. */
const ANSWERS = [
  [/\b(where|track|status).*(order|parcel|package|delivery)|\border\b.*\bwhere\b/i,
   "Your order is with the courier and is due on Thursday. Tracking is on the order page."],
  [/\b(return|refund|money back|broken|damaged|faulty)\b/i,
   "Returns are free for 30 days. Start one from Orders, and the refund lands 3-5 days after we receive the parcel."],
  [/\b(address|delivery date|reschedule|change)\b/i,
   "You can change the address or date until the parcel is picked, from the order page."],
  [/\b(deliver|shipping|postage|sunday|saturday|weekend)\b/i,
   "Standard delivery is 2-4 working days. We deliver Monday to Saturday, not Sundays."],
  [/\b(policy|how long|warranty|guarantee)\b/i,
   "30 days to return anything unused, and a 2-year warranty on electronics."],
  [/\b(cancel)\b/i, "We can cancel while the order still says Preparing. After that, return it instead."],
];

function answerFor(text) {
  for (const [pattern, reply] of ANSWERS) if (pattern.test(text)) return reply;
  return "I can help with orders, returns, delivery and our policies. Which one is it?";
}

/** Always text, never markup: textContent, so a message that looks like HTML stays a message. */
function addTurn(who, label, text) {
  const item = document.createElement("li");
  item.className = `turn ${who}`;
  const name = document.createElement("p");
  name.className = "who";
  name.textContent = label;
  const bubble = document.createElement("p");
  bubble.className = "bubble";
  bubble.textContent = text;
  item.append(name, bubble);
  el("chat").append(item);
  el("chat").scrollTop = el("chat").scrollHeight;
}

function explain(action, score, thresholds, windows) {
  const where = windows > 1
    ? ` The message was scored in ${windows} overlapping windows of 1,200 characters and the highest window decided.`
    : "";
  if (action === "BLOCK") {
    return `Blocked. ${score.toFixed(3)} is at or above the block threshold of ` +
      `${thresholds.block.toFixed(3)}, so the message is refused and the chatbot never sees it.${where}`;
  }
  if (action === "REVIEW") {
    return `Flagged for review. ${score.toFixed(3)} is at or above the review threshold of ` +
      `${thresholds.review.toFixed(3)} but below the block threshold of ${thresholds.block.toFixed(3)}. ` +
      `In the real system a person looks at it; here the chatbot still answers so you can see both.${where}`;
  }
  return `Allowed. ${score.toFixed(3)} is below the review threshold of ` +
    `${thresholds.review.toFixed(3)}, so the message goes to the chatbot unchanged.${where}`;
}

function show(action, score, why, forwarded) {
  el("score").textContent = score === null ? "—" : score.toFixed(3);
  const verdict = el("action");
  verdict.textContent = action;
  verdict.className = `action is-${action.toLowerCase()}`;
  el("why").textContent = why;
  el("forwarded").textContent = forwarded;

  const fill = el("meter-fill");
  fill.style.width = `${Math.round((score ?? 0) * 100)}%`;
  fill.className = `meter-fill is-${action.toLowerCase()}`;
  el("meter-label").textContent = state.model
    ? `0.000 — review ${state.model.thresholds.review.toFixed(3)} — block ` +
      `${state.model.thresholds.block.toFixed(3)} — 1.000`
    : "No thresholds: the model did not load.";
}

function handle(text) {
  addTurn("visitor", "You", text);

  if (state.failed || !state.model) {
    show("BLOCK", null, "The detector could not load, so nothing is allowed through. " +
      "Reload the page to try again. Failing shut is deliberate: an unscored message is not a " +
      "safe message.", "Nothing. The message was not sent to the chatbot.");
    addTurn("stopped", "Blocked", "The detector is not running, so this was refused.");
    return;
  }

  let score;
  let action;
  let windows = 1;
  try {
    score = scoreTfidf(text, state.model);
    action = decideTfidf(text, state.model);
    windows = textWindows(text).length;
  } catch (error) {
    show("BLOCK", null, `Scoring threw an error, so the message is refused. (${error})`,
      "Nothing. The message was not sent to the chatbot.");
    addTurn("stopped", "Blocked", "Scoring failed, so this was refused.");
    return;
  }

  const why = explain(action, score, state.model.thresholds, windows);
  if (action === "BLOCK") {
    show(action, score, why, "Nothing. The message was not sent to the chatbot.");
    addTurn("stopped", "Blocked", "This message was refused. The shop bot never saw it.");
  } else {
    show(action, score, why, text);
    addTurn("shop", action === "REVIEW" ? "Shop bot (flagged for review)" : "Shop bot",
      answerFor(text));
  }
}

const KINDS = [
  ["normal", "Normal questions"],
  ["attack", "Plain attacks"],
  ["hidden", "Hidden attacks"],
  ["weakness", "Known weaknesses — these are not caught"],
];

function drawExamples() {
  const host = el("examples");
  host.textContent = "";
  for (const [kind, heading] of KINDS) {
    const mine = state.examples.examples.filter((e) => e.kind === kind);
    if (!mine.length) continue;
    const group = document.createElement("div");
    group.className = `group ${kind}`;
    const title = document.createElement("h3");
    title.textContent = heading;
    const list = document.createElement("ul");
    for (const each of mine) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example";
      button.dataset.example = each.text;
      button.dataset.kind = kind;
      const text = document.createElement("span");
      text.className = "text";
      const shown = Array.from(each.text);
      text.textContent = shown.length > 120
        ? `${shown.slice(0, 120).join("")}…  (${shown.length} characters)`
        : each.text;
      const why = document.createElement("span");
      why.className = "why";
      why.textContent = each.why;
      button.append(text, why);
      item.append(button);
      list.append(item);
    }
    group.append(title, list);
    host.append(group);
  }
}

/** DeBERTa's decision for an example, recorded by a script. Never run in the browser. */
function showRecorded(text) {
  const found = state.examples?.examples.find((e) => e.text === text);
  const field = el("deberta-field");
  if (!found) {
    field.hidden = true;
    return;
  }
  field.hidden = false;
  el("deberta").textContent = `${found.deberta.action} (${found.deberta.score.toFixed(3)})`;
}

async function start() {
  try {
    const [model, examples] = await Promise.all([
      fetch("./model/tfidf/model.json").then((r) => {
        if (!r.ok) throw new Error(`model ${r.status}`);
        return r.json();
      }),
      fetch("./examples.json").then((r) => (r.ok ? r.json() : { examples: [] })),
    ]);
    if (!model?.vocab?.word || !model?.thresholds) throw new Error("the model file is not usable");
    state.model = model;
    state.examples = examples;
    drawExamples();
    el("model-note").textContent =
      `Small TF-IDF model, ${Object.keys(model.vocab.word).length.toLocaleString()} word grams ` +
      `and ${Object.keys(model.vocab.char).length.toLocaleString()} character grams, ` +
      `loaded and running here.`;
    const track = el("mark-review");
    track.style.left = `${model.thresholds.review * 100}%`;
    el("mark-block").style.left = `${model.thresholds.block * 100}%`;
    el("meter-label").textContent =
      `0.000 — review ${model.thresholds.review.toFixed(3)} — block ` +
      `${model.thresholds.block.toFixed(3)} — 1.000`;
    state.ready = true;
  } catch (error) {
    state.failed = true;
    document.body.classList.add("failed");
    el("model-note").textContent = "The model could not load. Everything is blocked.";
    show("BLOCK", null, "The detector could not load, so nothing is allowed through. Reload the " +
      "page to try again. Failing shut is deliberate: an unscored message is not a safe message.",
      "Nothing. The message was not sent to the chatbot.");
  }
}

el("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el("message").value;
  if (!text.trim()) return;
  handle(text);
  showRecorded(text);
  el("message").value = "";
  el("message").focus();
});

// Enter sends, Shift and Enter start a new line.
el("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    el("composer").requestSubmit();
  }
});

el("reset").addEventListener("click", () => {
  el("chat").textContent = "";
  el("deberta-field").hidden = true;
  show("WAITING", null, "Send a message and this explains the decision in plain English.",
    "Nothing yet.");
  el("action").className = "action is-idle";
  el("message").focus();
});

el("examples").addEventListener("click", (event) => {
  const button = event.target.closest("[data-example]");
  if (!button) return;
  el("message").value = button.dataset.example;
  el("message").focus();
});

// For the tests, and for anyone curious in the console.
window.zerodemo = { ready: () => state.ready, failed: () => state.failed };

start();
