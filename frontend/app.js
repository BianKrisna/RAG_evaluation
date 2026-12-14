// Frontend for the RAG demo. Plain JavaScript, no libraries.
// Safety rule: data from the API is only put into the page with textContent
// (inside the el() helper), never as HTML.

// ---------- small helpers ----------

/** Make an element: el("p", {className: "x"}, "text", childElement, ...) */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "dataset") Object.assign(node.dataset, value);
    else node[key] = value;
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** Call the API; throws an Error with the server's message if it fails. */
async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    let detail = data.detail ?? response.statusText;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; "); // 422 from FastAPI
    throw new Error(`${response.status}: ${detail}`);
  }
  return data;
}

const $ = (id) => document.getElementById(id);
const fmt = (x) => (x === null || x === undefined ? "–" : x.toFixed(3));
const label = (name) => name.replaceAll("_", " ");
// PyMuPDF counts pages from 0; people count from 1.
const pageLabel = (chunk) => `page ${chunk.page + 1}`;

function withBold(text) {
  return text.split(/\*\*(.+?)\*\*/g).map((part, i) => (i % 2 === 1 ? el("b", {}, part) : part));
}

function notice(kind, text) {
  return el("div", { className: `notice ${kind}`, role: kind === "error" ? "alert" : "status" }, text);
}

// ---------- tabs ----------

const tabs = ["ask", "compare", "results"];
function showTab(name) {
  for (const tab of tabs) {
    $(`tab-${tab}`).setAttribute("aria-selected", String(tab === name));
    $(`panel-${tab}`).hidden = tab !== name;
  }
  if (name === "results") loadRuns();   // only the first time (see loadRuns)
}
for (const tab of tabs) $(`tab-${tab}`).addEventListener("click", () => showTab(tab));

// ---------- header status ----------

async function loadStatus() {
  const box = $("status");
  try {
    const s = await api("/api/status");
    if (s.ollama_ok === false) {
      box.className = "status bad";
      box.textContent = `Local LLM not ready: ${s.problem}. Retrieval still works.`;
    } else {
      box.className = "status ok";
      box.textContent = `${s.provider}: ${s.model} · judge ${s.judge_model}`;
    }
  } catch (error) {
    box.className = "status bad";
    box.textContent = `API not reachable (${error.message})`;
  }
}

// ---------- shared pieces for answers ----------

function chunkList(chunks) {
  return el("div", { className: "chunks" },
    chunks.map((chunk) =>
      el("details", { className: "chunk" },
        el("summary", {},
          el("span", { className: "page" }, pageLabel(chunk)),
          el("span", { className: "preview" }, chunk.text.slice(0, 90).replace(/\s+/g, " ") + "…")),
        el("p", {}, chunk.text))));
}

function answerCard(result, { title = null } = {}) {
  return el("div", { className: "card" },
    title && el("h2", {}, title),
    el("div", { className: "meta" },
      `${result.architecture} · ${result.seconds} s · ${result.chunks.length} chunks retrieved`),
    result.error && notice("error", `The LLM failed, so there is no answer. Retrieved chunks are still shown. (${result.error})`),
    result.answer && el("p", { className: "answer" }, withBold(result.answer)),
    el("h3", {}, "Retrieved chunks"),
    chunkList(result.chunks));
}

/** Disable the button and show a waiting message while `work` runs. */
async function withLoading(form, output, message, work) {
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  output.replaceChildren(notice("loading", message));
  try {
    await work();
  } catch (error) {
    output.replaceChildren(notice("error", error.message));
  } finally {
    button.disabled = false;
  }
}

// Ctrl/Cmd + Enter sends the form from the textarea.
for (const id of ["ask-question", "compare-question"]) {
  $(id).addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) event.target.form.requestSubmit();
  });
}

// ---------- example questions ----------

async function loadExamples() {
  try {
    const examples = await api("/api/examples");
    for (const [boxId, textareaId] of [["ask-examples", "ask-question"], ["compare-examples", "compare-question"]]) {
      $(boxId).replaceChildren(
        el("span", { className: "hint" }, "Try:"),
        ...examples.map((ex) =>
          el("button", {
            type: "button",
            title: ex.question,
            onclick: () => { $(textareaId).value = ex.question; $(textareaId).focus(); },
          }, el("b", {}, label(ex.type)), ex.question)));
    }
  } catch {
    // Examples are only a help; the page works without them.
  }
}

// ---------- Ask tab ----------

let architectures = [];

async function loadArchitectures() {
  architectures = await api("/api/architectures");
  const select = $("ask-arch");
  select.replaceChildren(...architectures.map((a) => el("option", { value: a.name }, a.name)));
  select.value = architectures.some((a) => a.name === "reranked") ? "reranked" : architectures[0]?.name;
  const showHint = () => {
    $("ask-arch-hint").textContent = architectures.find((a) => a.name === select.value)?.description ?? "";
  };
  select.addEventListener("change", showHint);
  showHint();
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const output = $("ask-output");
  const question = $("ask-question").value.trim();
  const architecture = $("ask-arch").value;
  withLoading(event.target, output, "Thinking… (the first question can take ~30 s while the model loads)", async () => {
    const result = await api("/api/ask", { question, architecture });
    output.replaceChildren(answerCard(result));
  });
});

// ---------- Compare tab ----------

$("compare-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const output = $("compare-output");
  const question = $("compare-question").value.trim();
  withLoading(event.target, output, "Asking all 3 architectures, one after another…", async () => {
    const data = await api("/api/compare", { question });
    output.replaceChildren(
      el("div", { className: "columns" },
        data.results.map((r) => answerCard(r, { title: r.architecture }))));
  });
});

// ---------- Results tab ----------

let runsLoaded = false;

async function loadRuns() {
  if (runsLoaded) return;
  runsLoaded = true;
  const select = $("run-select");
  const output = $("results-output");
  try {
    const runs = await api("/api/results");
    if (runs.length === 0) {
      output.replaceChildren(notice("warn", "No saved runs yet. Run eval_rag.py to create one in results/."));
      return;
    }
    select.replaceChildren(...runs.map((run) =>
      el("option", { value: run.id },
        `${run.date.replace("T", " ")} · ${run.questions} questions · ${run.provider}`)));
    select.addEventListener("change", () => showRun(select.value));
    showRun(runs[0].id);
  } catch (error) {
    runsLoaded = false;   // allow a retry on the next visit
    output.replaceChildren(notice("error", error.message));
  }
}

/** A table with one row per architecture; the best value of each column is bold. */
function scoreTable(rows, columns, extra = null) {
  const best = {};
  for (const c of columns) {
    const values = Object.values(rows).map((r) => r[c]).filter((v) => v !== null && v !== undefined);
    best[c] = values.length ? Math.max(...values.map((v) => Number(v.toFixed(3)))) : null;
  }
  const many = Object.keys(rows).length > 1;
  return el("div", { className: "table-wrap" },
    el("table", {},
      el("thead", {}, el("tr", {},
        el("th", { scope: "col" }, "architecture"),
        columns.map((c) => el("th", { scope: "col" }, label(c))),
        extra && extra.header.map((h) => el("th", { scope: "col" }, h)))),
      el("tbody", {}, Object.entries(rows).map(([name, row]) =>
        el("tr", {},
          el("th", { scope: "row" }, name),
          columns.map((c) => {
            const value = row[c];
            const isBest = many && value !== null && value !== undefined && Number(value.toFixed(3)) === best[c];
            return el("td", { className: isBest ? "best" : "" }, fmt(value));
          }),
          extra && extra.cells(name).map((x) => el("td", {}, x)))))));
}

async function showRun(runId) {
  const output = $("results-output");
  output.replaceChildren(notice("loading", "Loading…"));
  try {
    const run = await api(`/api/results/${encodeURIComponent(runId)}`);
    const s = run.settings;
    $("run-info").textContent =
      `Dataset ${run.dataset} · ${run.n_questions} questions per architecture` +
      (run.limit ? ` (--limit ${run.limit})` : "") +
      ` · answers ${s.model}, judge ${s.judge_model} · scores from 0 to 1, best in each column is bold`;
    const hasProblems = Object.values(run.problems).some((p) => p.crashed + p.judge_failures > 0);
    output.replaceChildren(
      el("div", { className: "card" },
        el("h2", {}, "Overall"),
        hasProblems && notice("warn", "Some runs crashed or were not judged. Do not compare these averages."),
        scoreTable(run.overall, run.metrics, {
          header: ["crashed", "judge failures"],
          cells: (name) => [run.problems[name].crashed, run.problems[name].judge_failures],
        })),
      el("div", { className: "card" },
        el("h2", {}, "By question type"),
        el("p", { className: "hint" },
          "Each cell is the mean over that type's questions only, so small differences are noise. " +
          "A missing type means the metric does not apply (e.g. unanswerable questions have no evidence page)."),
        el("div", { className: "by-type" },
          run.metrics.map((metric) =>
            el("div", {},
              el("h3", {}, label(metric)),
              scoreTable(run.by_type[metric].rows, run.by_type[metric].types))))));
  } catch (error) {
    output.replaceChildren(notice("error", error.message));
  }
}

// ---------- start ----------

loadStatus();
loadExamples();
loadArchitectures().catch((error) => $("ask-output").replaceChildren(notice("error", error.message)));
