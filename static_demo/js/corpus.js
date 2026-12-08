(function () {
  "use strict";
  const DATA = window.DEMO_DATA, GK = window.GraphKit, model = window.CorpusModel.create(DATA);
  const state = model.state, $ = (id) => document.getElementById(id);
  const modes = ["documents", "questions", "corpus"], panels = ["corpusDocuments", "corpusQuestions", "corpusAll"];
  const cache = new Map(), selected = new Map(), legendButtons = new Map();
  let active = false, current = null;
  function el(tag, className, text) {
    const node = document.createElement(tag); if (className) node.className = className;
    if (text !== undefined) node.textContent = text; return node;
  }
  function button(text, className, action) {
    const node = el("button", className, text); node.type = "button"; node.addEventListener("click", action); return node;
  }
  function sourceButtons(root, docs, nodeId) {
    root.replaceChildren();
    docs.forEach((doc) => root.appendChild(button(doc.title, "corpus-source", () => { openDocument(doc.id, nodeId); $("corpusDocumentSelect").focus(); })));
    if (!docs.length) root.appendChild(el("p", "panel-note", "Документы с этими фактами не найдены."));
  }
  function factRow(fact) {
    const row = el("div", "corpus-fact-row");
    row.appendChild(el("p", "", `${fact.subject} — ${fact.relation} — ${fact.object}`));
    if (fact.qualifiers && fact.qualifiers.length) row.appendChild(el("p", "panel-note", fact.qualifiers.map((q) => `${q.relation}: ${q.object}`).join("; ")));
    return row;
  }
  function renderReading() {
    const doc = model.documents.get(state.documentId);
    $("corpusDocumentSelect").value = doc.id; $("corpusDocumentTitle").textContent = doc.title;
    $("corpusDocumentCount").textContent = `${doc.triplets.length} извлечённых фактов`;
    $("corpusDocumentText").textContent = doc.text || "Исходный текст этого досье отсутствует в примере. Ниже доступны извлечённые факты и документы, связанные через общий граф.";
    $("corpusDocumentFacts").replaceChildren();
    doc.triplets.forEach((fact) => {
      const row = factRow(fact), actions = el("div", "corpus-fact-actions");
      [...new Set([fact.subject, fact.object])].forEach((name) => actions.appendChild(button(name, "corpus-entity-link", () => inspectInCurrent(name))));
      row.appendChild(actions); $("corpusDocumentFacts").appendChild(row);
    });
    const info = model.question(state.questionIndex);
    $("corpusQuestionSelect").value = String(state.questionIndex);
    $("corpusQuestionTitle").textContent = info.qa.question; $("corpusAnswer").textContent = info.qa.answer;
    sourceButtons($("corpusQuestionSources"), info.sources);
  }
  function renderModes() {
    modes.forEach((mode, i) => {
      const tab = $("corpusTab-" + mode), enabled = state.mode === mode;
      tab.classList.toggle("active", enabled); tab.setAttribute("aria-selected", String(enabled)); tab.tabIndex = enabled ? 0 : -1;
      $(panels[i]).hidden = !enabled;
    });
    $("corpusWorkspace").classList.toggle("corpus-wide", state.mode === "corpus");
    $("corpusEntitySearch").value = state.search;
    const context = model.context();
    $("corpusGraphTitle").textContent = state.mode === "documents" ? "Граф выбранного документа" : state.mode === "questions" ? "Подграф выбранного вопроса" : "Граф всего корпуса";
    $("corpusGraphContext").textContent = state.mode === "documents" ? model.documents.get(state.documentId).title : state.mode === "questions" ? model.question(state.questionIndex).qa.question : `${DATA.documents.length} связанных бизнес-досье`;
    legendButtons.forEach((control, bucket) => {
      control.disabled = state.mode !== "corpus";
      control.setAttribute("aria-pressed", String(state.mode !== "corpus" || !state.hiddenBuckets.has(bucket)));
      control.classList.toggle("dim", state.mode === "corpus" && state.hiddenBuckets.has(bucket));
    });
  }
  function applyFilters() {
    if (!current) return;
    const handle = current.handle, hidden = new Set();
    handle.nodesDS.forEach((node) => {
      if (!node.__isStatement && state.mode === "corpus" && state.hiddenBuckets.has(node.__bucket)) hidden.add(node.id);
    });
    handle.nodesDS.forEach((node) => {
      if (node.__isStatement && node.__endpoints.some((id) => hidden.has(id))) hidden.add(node.id);
    });
    handle.nodesDS.forEach((node) => handle.nodesDS.update({ id: node.id, hidden: hidden.has(node.id) }));
    handle.edgesDS.forEach((edge) => handle.edgesDS.update({ id: edge.id, hidden: hidden.has(edge.from) || hidden.has(edge.to) }));
    const chosen = selected.get(model.context().key);
    if (chosen && hidden.has(chosen)) { selected.delete(model.context().key); handle.network.unselectAll(); renderInspector(); }
  }
  function ensureGraph() {
    if (!active) return;
    const context = model.context();
    cache.forEach((entry) => { entry.host.hidden = true; });
    let entry = cache.get(context.key);
    if (!entry) {
      const host = el("div", "graph-container corpus-network"); $("corpusGraphHosts").appendChild(host);
      const handle = GK.renderNetwork(host, context.facts, { highlightEntities: context.highlights, onNodeClick: (id) => {
        if (!active || model.context().key !== context.key) return;
        if (id) selected.set(context.key, String(id)); else selected.delete(context.key);
        renderInspector();
      } });
      entry = { host, handle }; cache.set(context.key, entry);
    }
    entry.host.hidden = false; current = entry; applyFilters();
    requestAnimationFrame(() => { if (active && current === entry) entry.handle.network.redraw(); });
  }
  function renderInspector() {
    const id = selected.get(model.context().key), root = $("corpusInspector");
    root.hidden = !id; $("corpusGraphBody").classList.toggle("has-inspector", Boolean(id));
    if (!id) return;
    const facts = model.factsForNode(id), statement = id.startsWith("st:");
    $("corpusNodeTitle").textContent = statement ? "Утверждение с квалификаторами" : id;
    $("corpusNodeType").textContent = statement ? "Уточняющие сведения относятся к конкретному факту." : GK.BUCKET_LABEL[GK.entityBucket(id)];
    $("corpusOpenInAll").hidden = state.mode === "corpus";
    sourceButtons($("corpusNodeSources"), model.sources(facts), id);
    $("corpusNodeFacts").replaceChildren();
    facts.slice(0, 12).forEach((fact) => $("corpusNodeFacts").appendChild(factRow(fact)));
    if (facts.length > 12) $("corpusNodeFacts").appendChild(el("p", "panel-note", `Показано 12 из ${facts.length} фактов. Остальные доступны в документах-источниках.`));
    if (current) requestAnimationFrame(() => current.handle.network.redraw());
  }
  function focusNode(id) {
    if (!current) return;
    const exists = model.context().facts.some((fact) => fact.subject === id || fact.object === id || fact.qualifiers?.some((q) => q.object === id) || "st:" + fact.id === id);
    if (!exists) return;
    if (state.mode === "corpus" && !id.startsWith("st:")) state.hiddenBuckets.delete(GK.entityBucket(id));
    selected.set(model.context().key, id); renderModes(); applyFilters(); renderInspector();
    current.handle.network.selectNodes([id]); current.handle.network.focus(id, { scale: 1.15, animation: true });
  }
  function inspectInCurrent(id) { ensureGraph(); focusNode(id); }
  function setMode(mode) {
    if (!modes.includes(mode)) return;
    state.mode = mode; renderModes(); ensureGraph(); renderInspector();
    if (mode === "corpus") renderSearch();
  }
  function openDocument(id, nodeId) {
    if (!model.documents.has(id)) return;
    state.documentId = id; renderReading(); setMode("documents"); if (nodeId) focusNode(nodeId);
  }
  function renderSearch() {
    const root = $("corpusSearchResults"); root.replaceChildren();
    const matches = model.search(state.search);
    $("corpusSearchStatus").textContent = !state.search.trim() ? "" : matches.length ? `Найдено сущностей: ${matches.length}${matches.length > 8 ? ". Уточните запрос: показаны первые 8." : "."}` : "Ничего не найдено. Попробуйте другое имя или название.";
    matches.slice(0, 8).forEach((name) => root.appendChild(button(name, "corpus-source", () => focusNode(name))));
  }
  DATA.documents.forEach((doc) => { const option = el("option", "", doc.title); option.value = doc.id; $("corpusDocumentSelect").appendChild(option); });
  DATA.qa.forEach((qa, i) => { const option = el("option", "", qa.question); option.value = String(i); $("corpusQuestionSelect").appendChild(option); });
  modes.forEach((mode, i) => {
    const tab = $("corpusTab-" + mode); tab.addEventListener("click", () => setMode(mode));
    tab.addEventListener("keydown", (event) => {
      let target;
      if (event.key === "ArrowRight") target = (i + 1) % modes.length;
      if (event.key === "ArrowLeft") target = (i + modes.length - 1) % modes.length;
      if (event.key === "Home") target = 0;
      if (event.key === "End") target = modes.length - 1;
      if (target === undefined) return;
      event.preventDefault(); setMode(modes[target]); $("corpusTab-" + modes[target]).focus();
    });
  });
  Object.keys(GK.BUCKET_LABEL).forEach((bucket) => {
    const control = button("", "legend-chip", () => {
      if (state.mode !== "corpus") return;
      if (state.hiddenBuckets.has(bucket)) state.hiddenBuckets.delete(bucket); else state.hiddenBuckets.add(bucket);
      renderModes(); applyFilters();
    });
    const dot = el("span", "sw"); dot.style.background = GK.BUCKET_COLOR[bucket]; dot.setAttribute("aria-hidden", "true");
    control.append(dot, el("span", "", GK.BUCKET_LABEL[bucket])); legendButtons.set(bucket, control); $("corpusLegend").appendChild(control);
  });
  const statement = el("span", "corpus-statement-legend", "Квалификаторы — ромбы"); $("corpusLegend").appendChild(statement);
  $("corpusDocumentSelect").addEventListener("change", (event) => openDocument(event.target.value));
  $("corpusQuestionSelect").addEventListener("change", (event) => {
    const index = Number(event.target.value); if (!DATA.qa[index]) return;
    state.questionIndex = index; renderReading(); ensureGraph(); renderModes(); renderInspector();
  });
  $("corpusEntitySearch").addEventListener("input", (event) => { state.search = event.target.value; renderSearch(); });
  $("corpusEntitySearch").addEventListener("keydown", (event) => { if (event.key === "Enter") { const match = model.search(state.search)[0]; if (match) { event.preventDefault(); focusNode(match); } } });
  $("corpusResetFilters").addEventListener("click", () => { state.hiddenBuckets.clear(); state.search = ""; renderModes(); renderSearch(); applyFilters(); });
  $("corpusCloseNode").addEventListener("click", () => { selected.delete(model.context().key); if (current) current.handle.network.unselectAll(); renderInspector(); });
  $("corpusOpenInAll").addEventListener("click", () => { const id = selected.get(model.context().key); setMode("corpus"); if (id) focusNode(id); });
  renderReading(); renderModes();
  window.CorpusWorkspace = { activate() { active = true; ensureGraph(); renderInspector(); }, deactivate() { active = false; } };
})();
