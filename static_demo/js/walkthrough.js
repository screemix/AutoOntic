(function () {
  "use strict";
  const D = window.WalkthroughData, $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  let state, timer = null, refs = {};
  const changes = ["parking", "monitoring", "networks"];
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function svg(tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function variable(node, name, value) {
    if (node.style.setProperty) node.style.setProperty(name, value); else node.style[name] = value;
  }
  function activate(node, action) {
    node.setAttribute("tabindex", "0"); node.setAttribute("role", "button");
    node.addEventListener("click", action);
    node.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.stopPropagation(); action(); }
    });
  }
  function button(text, cls, action) {
    const node = el("button", cls, text); node.type = "button"; node.addEventListener("click", action); return node;
  }
  function reduced() { return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches; }
  function stop() { clearTimeout(timer); timer = null; state.animating = false; }
  function fact(id) { return D.facts.find((item) => item.id === id); }
  function canonical(id) { return D.nodes.find((item) => item.id === id); }
  function corrected(id) { const index = changes.indexOf(id); return state.step !== 0 && (index < 0 || state.correction > index); }
  function model() {
    const merged = state.step >= 3 || (state.step === 2 && state.merged);
    const nodes = D.rawNodes.map((node, index) => {
      const target = merged ? D.rawNodes.find((other) => other.id === node.canonical) : node;
      return { ...node, x: target.x, y: target.y, type: canonical(node.canonical).type,
        typed: state.step > 1 || (state.step === 1 && index < state.typed), hidden: merged && node.id !== node.canonical };
    });
    const edges = D.rawEdges.map((edge, index) => {
      const item = fact(edge.fact), fix = corrected(item.id);
      let from = edge.source, to = edge.target;
      if (item.raw && item.raw.reverse && fix) [from, to] = [to, from];
      if (merged) {
        from = D.rawNodes.find((node) => node.id === from).canonical;
        to = D.rawNodes.find((node) => node.id === to).canonical;
      }
      return { ...edge, from, to, label: fix ? item.canonicalRelation || item.relation : (item.raw || item).relation,
        oldLabel: (item.raw || item).relation, changed: fix && changes.includes(item.id), checked: state.step > 1 || state.checked > index,
        qualifier: item.qualifier, visible: state.step !== 0 || index < state.extracted };
    });
    return { nodes, edges };
  }
  function geometry(edge, nodes, offset = 0) {
    const from = nodes.find((node) => node.id === edge.from), to = nodes.find((node) => node.id === edge.to);
    const dx = to.x - from.x, dy = to.y - from.y;
    const scale = 1 / Math.max(Math.abs(dx) / 104, Math.abs(dy) / 38);
    return { d: `M${from.x + offset + dx * scale} ${from.y + dy * scale}L${to.x + offset - dx * scale} ${to.y - dy * scale}`,
      x: (from.x + to.x) / 2 + offset + (dx === 0 ? 16 : 0),
      y: (from.y + to.y) / 2 + (dx === 0 ? 0 : dy === 0 ? -50 : -15), anchor: dx === 0 ? "start" : "middle" };
  }
  function arrow(drawing, id) {
    const defs = svg("defs"), marker = svg("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
    marker.appendChild(svg("path", { d: "M0 0L10 5L0 10z", fill: "context-stroke" })); defs.appendChild(marker); drawing.appendChild(defs);
  }
  function trainingItem() {
    if (state.step === 7) return state.example < 3 ? D.paths[state.example] : D.structuredExamples[state.example - 3];
    return state.structure ? D.structuredExamples[state.structure - 1] : D.paths[state.hops - 1];
  }
  function selectionEdges() {
    if (state.step >= 6) return trainingItem().edges;
    return state.fact ? [fact(state.fact).edge] : [];
  }
  function answerNodes() { return state.step >= 6 ? trainingItem().answers || ["networks"] : []; }
  function sourceFragments(drawing) {
    drawing.append(svg("text", { x: 72, y: 28, "text-anchor": "start", class: "source-title" }, "Проектные требования"),
      svg("text", { x: 72, y: 62, "text-anchor": "start", class: "source-context" }, "Материалы подготовлены"),
      svg("text", { x: 72, y: 84, "text-anchor": "start", class: "source-context" }, "к совещанию."),
      svg("text", { x: 72, y: 470, "text-anchor": "start", class: "source-title" }, "Отчёт об эксплуатации"));
    refs.phrases = [];
    D.fragments.forEach((fragment) => {
      const group = svg("g", { class: "mapped-phrase", "data-source-facts": fragment.facts.join(" "), "aria-label": fragment.lines.join(" ") });
      group.appendChild(svg("rect", { x: 8, y: fragment.y - 18, width: 488, height: 50, rx: 6 }));
      fragment.lines.forEach((line, index) => group.appendChild(svg("text", { x: 72, y: fragment.y + 7 + (index - (fragment.lines.length - 1) / 2) * 22, "text-anchor": "start", "dominant-baseline": "middle" }, line)));
      activate(group, () => {
        const index = fragment.facts.indexOf(state.fact);
        selectFact(fragment.facts[(index + 1) % fragment.facts.length]);
      });
      drawing.appendChild(group); refs.phrases.push({ group, fragment });
    });
    drawing.appendChild(svg("path", { d: "M510 20V620", class: "source-divider" }));
  }
  function buildGraph() {
    const root = $("stageWorkspace"), scroll = el("div", "pipeline-scroll");
    const offset = state.step === 0 ? 520 : 0;
    const drawing = svg("svg", { viewBox: `0 0 ${offset + 870} 640`, preserveAspectRatio: offset ? "xMinYMid meet" : "xMidYMid meet", class: "pipeline-graph" + (offset ? " with-source" : "") + (state.step === 1 ? " is-ontology" : "") + (state.step >= 6 ? " is-training" : ""), role: "group", "aria-label": "Полный граф восьми фактов. Выберите ребро для связи с исходной фразой." });
    arrow(drawing, "pipeline-arrow");
    refs = { drawing, offset, nodes: {}, edges: {} };
    if (offset) sourceFragments(drawing);
    const current = model();
    current.edges.forEach((edge) => {
      const group = svg("g", { class: "pipeline-edge", "data-fact-id": edge.fact });
      const path = svg("path", { class: "pipeline-wire", "marker-end": "url(#pipeline-arrow)" });
      const hit = svg("path", { class: "edge-hit" });
      const old = svg("text", { class: "old-relation" }), label = svg("text", { class: "current-relation" });
      group.append(path, hit, old, label);
      activate(group, () => selectFact(edge.fact));
      let qualifier;
      if (edge.qualifier) {
        qualifier = svg("g", { class: "pipeline-qualifier", "data-qualifier-for": fact(edge.fact).edge });
        qualifier.append(svg("path", { d: "M0 -50V4", class: "qualifier-tether" }), svg("rect", { x: -90, y: 4, width: 180, height: 30, rx: 6 }), svg("text", { x: 0, y: 24, "text-anchor": "middle" }, edge.qualifier)); group.appendChild(qualifier);
      }
      drawing.appendChild(group); refs.edges[edge.fact] = { group, path, hit, old, label, qualifier, visible: false };
    });
    current.nodes.forEach((node) => {
      if (state.step >= 3 && node.hidden) return;
      const group = svg("g", { class: "pipeline-node", "data-node-id": node.id, "data-canonical-id": node.canonical });
      const box = svg("rect", { x: -104, y: -38, width: 208, height: 76, rx: 10 });
      const label = svg("text", { x: 0, y: -11, "text-anchor": "middle", "dominant-baseline": "middle", class: "entity-label" }, node.label);
      const previousType = svg("text", { x: 0, y: 11, "text-anchor": "middle", "dominant-baseline": "middle", class: "previous-type" }, node.rawType);
      const type = svg("text", { x: 0, y: 11, "text-anchor": "middle", "dominant-baseline": "middle", class: "entity-type" }, node.type);
      const answer = svg("text", { x: 0, y: -51, "text-anchor": "middle", class: "graph-answer-label" }, "Ответ");
      group.append(box, label, previousType, type, answer);
      activate(group, () => {
        const id = state.merged ? node.canonical : node.id;
        const related = model().edges.filter((edge) => [edge.from, edge.to].includes(id));
        const index = related.findIndex((edge) => edge.fact === state.fact);
        if (related.length) selectFact(related[(index + 1) % related.length].fact);
      });
      drawing.appendChild(group); refs.nodes[node.id] = { group, label, type, previousType, answer, visible: false };
    });
    refs.flight = svg("g", { class: "flight-layer", "aria-hidden": "true" }); drawing.appendChild(refs.flight);
    scroll.appendChild(drawing); root.appendChild(scroll);
    if (offset && drawing.querySelectorAll) {
      const sourceTexts = Array.from(drawing.querySelectorAll(".source-title, .source-context, .mapped-phrase text"));
      const alignSourceColumn = () => {
        // Centre the column by its widest line while keeping a shared left edge.
        const width = Math.max(0, ...sourceTexts.map(text => text.getComputedTextLength()));
        if (width) sourceTexts.forEach(text => text.setAttribute("x", String(252 - width / 2)));
      };
      alignSourceColumn();
      if (document.fonts) document.fonts.ready.then(alignSourceColumn);
    }
    if (state.step >= 6) {
      const legend = el("div", "training-legend"); legend.append(el("span", "subgraph-key", "Основание вопроса"), el("span", "answer-key", "Ответ")); root.appendChild(legend);
      refs.training = el("div", "training-prompt"); root.appendChild(refs.training);
    }
  }
  function updateGraph() {
    const current = model(), selected = new Set(selectionEdges()), answers = new Set(answerNodes());
    const visibleNodes = new Set();
    current.edges.filter((edge) => edge.visible).forEach((edge) => { visibleNodes.add(edge.from); visibleNodes.add(edge.to); });
    const active = new Set();
    current.edges.filter((edge) => selected.has(fact(edge.fact).edge)).forEach((edge) => { active.add(edge.from); active.add(edge.to); });
    current.nodes.forEach((node) => {
      const ref = refs.nodes[node.id]; if (!ref) return;
      const visible = state.step !== 0 || visibleNodes.has(node.id);
      ref.group.setAttribute("class", "pipeline-node" + (visible ? " is-visible" : "") + (node.typed ? " is-typed" : "") + (state.step === 1 && state.correction === 0 ? " is-typing" : "") + (node.hidden ? " is-merged-alias" : "") + (active.has(node.id) ? " is-active" : "") + (answers.has(node.canonical) ? " is-answer" : ""));
      ref.group.style.transform = `translate(${node.x + refs.offset}px, ${node.y}px)`;
      const showThreeLines = node.typed && state.step === 1 && state.correction === 0;
      ref.label.setAttribute("y", showThreeLines ? -20 : -11);
      ref.previousType.setAttribute("y", showThreeLines ? 0 : 11);
      ref.type.setAttribute("y", showThreeLines ? 20 : 11);
      ref.group.setAttribute("aria-label", node.label + ", " + (node.typed ? node.type : node.rawType));
      ref.group.setAttribute("aria-hidden", String(!visible || node.hidden)); ref.group.setAttribute("tabindex", visible && !node.hidden ? "0" : "-1");
      ref.group.setAttribute("data-raw-type", node.rawType);
      ref.group.setAttribute("data-type", node.typed ? node.type : node.rawType);
      ref.visible = visible;
    });
    current.edges.forEach((edge) => {
      const ref = refs.edges[edge.fact], geo = geometry(edge, current.nodes, refs.offset);
      ref.path.setAttribute("d", geo.d); ref.hit.setAttribute("d", geo.d);
      ref.group.setAttribute("class", "pipeline-edge" + (edge.visible ? " is-visible" : "") + (edge.changed ? " is-corrected" : "") + (edge.checked ? " is-checked" : "") + (selected.has(fact(edge.fact).edge) ? " is-active" : ""));
      ref.group.setAttribute("data-source", edge.from); ref.group.setAttribute("data-target", edge.to);
      ref.group.setAttribute("data-relation", edge.label);
      ref.group.setAttribute("aria-label", `${current.nodes.find(n => n.id === edge.from).label} — ${edge.label} — ${current.nodes.find(n => n.id === edge.to).label}`);
      ref.group.setAttribute("aria-hidden", String(!edge.visible)); ref.group.setAttribute("tabindex", edge.visible ? "0" : "-1");
      ref.old.textContent = edge.changed ? edge.oldLabel : "";
      ref.old.setAttribute("x", geo.x); ref.old.setAttribute("y", geo.y - 18); ref.old.setAttribute("text-anchor", geo.anchor);
      ref.label.textContent = edge.label + (edge.checked && state.step === 1 ? " ✓" : "");
      ref.label.setAttribute("x", geo.x); ref.label.setAttribute("y", geo.y); ref.label.setAttribute("text-anchor", geo.anchor);
      if (ref.qualifier) ref.qualifier.setAttribute("transform", `translate(${geo.x} ${geo.y + 100})`);
      ref.visible = edge.visible;
    });
    if (refs.phrases) refs.phrases.forEach(({ group, fragment }) => group.setAttribute("class", "mapped-phrase" + (fragment.facts.includes(state.fact) ? " is-selected" : "")));
    if (state.step >= 6) updateTraining();
  }
  function flyFact() {
    refs.flight.replaceChildren();
    if (state.step !== 0 || reduced() || state.fact) return;
    const item = D.facts[state.extracted - 1], raw = item.raw || item;
    const current = model(), edge = current.edges.find((part) => part.fact === item.id), geo = geometry(edge, current.nodes, refs.offset);
    const from = current.nodes.find(node => node.id === edge.from), to = current.nodes.find(node => node.id === edge.to);
    const positions = { project: [[15,110],[77,110],[15,132]], year: [[15,180],[15,202],[120,202]], requirements: [[15,180],[115,180],[130,180]], buildings: [[15,250],[163,250],[15,272]], parking: [[15,320],[50,320],[15,342]], monitoring: [[15,390],[86,390],[15,412]], networks: [[15,510],[156,510],[15,532]], risks: [[15,580],[65,580],[15,602]] }[item.id];
    [raw.subject, raw.relation, raw.object].forEach((text, index) => {
      const [sourceX, y] = positions[index];
      const x = sourceX + 100;
      const target = index === 0 ? { x: from.x + refs.offset - 90, y: from.y - 7 } : index === 2 ? { x: to.x + refs.offset - 90, y: to.y - 7 } : { x: geo.x - text.length * 3.5, y: geo.y };
      const token = svg("text", { x, y, class: "graph-flying-token" }, text);
      variable(token, "--travel-x", (target.x - x) + "px"); variable(token, "--travel-y", (target.y - y) + "px");
      token.style.animationDelay = (index * .12) + "s"; refs.flight.appendChild(token);
    });
  }
  function selectFact(id) {
    stop(); state.fact = id;
    if (state.step === 0) { state.extracted = D.facts.length; refs.flight.replaceChildren(); refs.drawing.classList.add("is-inspecting"); }
    updateGraph();
    const current = model().edges.find((edge) => edge.fact === id), item = fact(id);
    const nodes = model().nodes, from = nodes.find(node => node.id === current.from), to = nodes.find(node => node.id === current.to);
    const quote = D.fragments.find(fragment => fragment.facts.includes(id)).lines.join(" ");
    const detail = $("mappingDetail"); detail.hidden = false; detail.replaceChildren();
    detail.append(el("strong", "", `${from.label} → ${current.label} → ${to.label}`), el("p", "", `${D.documents[item.source].title}: «${quote}»`));
    if (state.step === 1 && current.checked) detail.appendChild(el("p", "", `✓ ${canonical(from.canonical).type} → ${current.label} → ${canonical(to.canonical).type}`));
  }
  const question = "Какая система в жилом комплексе контролирует сети, связанные с эксплуатационными рисками?";
  function buildAnswer() {
    if (state.step === 4) { buildRetrieval(); return; }
    const root = $("stageWorkspace"); root.appendChild(el("p", "graph-question", question));
    const scroll = el("div", "answer-scroll"), drawing = svg("svg", { viewBox: "0 0 1160 310", class: "answer-chain", role: "img", "aria-label": "Жилой комплекс — система мониторинга — инженерные сети — эксплуатационные риски" });
    arrow(drawing, "answer-arrow"); refs = { links: [], answerNodes: [] };
    ["complex", "monitoring", "networks", "risks"].forEach((id, index) => {
      const x = 130 + index * 300, node = canonical(id), group = svg("g", { class: "chain-node", transform: `translate(${x} 135)` });
      group.appendChild(svg("rect", { x: -104, y: -38, width: 208, height: 76, rx: 10 }));
      if (id === "risks") group.append(svg("text", { x: 0, y: -3, "text-anchor": "middle" }, "эксплуатационные"), svg("text", { x: 0, y: 19, "text-anchor": "middle" }, "риски"));
      else group.appendChild(svg("text", { x: 0, y: 5, "text-anchor": "middle" }, node.label));
      drawing.appendChild(group); refs.answerNodes.push(group);
      if (index === 3) return;
      const edge = D.edges.find(item => item.id === D.answerPath[index]);
      const link = svg("g", { class: "chain-link", "data-answer-edge": edge.id });
      link.append(svg("path", { d: `M${x + 104} 135H${x + 196}`, class: "chain-wire", "marker-end": "url(#answer-arrow)" }),
        svg("text", { x: x + 150, y: 73, "text-anchor": "middle", class: "chain-relation" }, state.step === 4 && index === 1 ? "?" : edge.label));
      const source = D.documents[fact(edge.fact).source].title;
      link.appendChild(svg("text", { x: x + 150, y: 220, "text-anchor": "middle", class: "chain-source" }, state.step === 4 && index === 1 ? "Фрагмент не найден" : source));
      drawing.appendChild(link); refs.links.push(link);
    });
    scroll.appendChild(drawing); root.appendChild(scroll);
    refs.answer = el("div", "explicit-answer", ""); refs.reason = el("p", "answer-reason"); root.append(refs.answer, refs.reason);
  }
  function buildRetrieval() {
    const root = $("stageWorkspace"); root.appendChild(el("p", "graph-question", question));
    const retrieved = el("section", "rag-passages"); retrieved.setAttribute("aria-label", "Найденные фрагменты для RAG");
    ["monitoring", "risks", "year"].forEach((id, index) => {
      const item = fact(id), quote = D.fragments.find(fragment => fragment.facts.includes(id));
      const card = el("article", "rag-passage"); card.setAttribute("data-retrieved-fact", id); card.style.animationDelay = (index * .2) + "s";
      card.append(el("small", "", D.documents[item.source].title), el("p", "", quote.lines.join(" "))); retrieved.appendChild(card);
    }); root.appendChild(retrieved);
    const missed = el("div", "rag-missed"); missed.setAttribute("data-missed-fact", "networks");
    missed.append(el("strong", "", "Не попало в выдачу ретрива в RAG"), el("p", "", D.fragments.find(fragment => fragment.facts.includes("networks")).lines.join(" ")));
    root.appendChild(missed);
    refs = { answer: el("div", "explicit-answer"), reason: el("p", "answer-reason") }; root.append(refs.answer, refs.reason);
  }
  function updateAnswer() {
    const missing = state.step === 4;
    if (!missing) refs.links.forEach((link, index) => link.setAttribute("class", "chain-link" + (missing && index === 1 ? " is-missing" : "") + (!missing && index < state.progress ? " is-found" : "")));
    if (!missing) refs.answerNodes.forEach((node, index) => node.setAttribute("class", "chain-node" + (!missing && state.progress === 3 && index === 1 ? " is-answer" : "")));
    refs.answer.textContent = missing ? "Ответ не подтверждён" : state.progress === 3 ? "Ответ: система мониторинга." : "";
    refs.answer.hidden = !refs.answer.textContent;
    refs.reason.textContent = missing ? "Известно, что система входит в комплекс и что сети связаны с рисками. Кто контролирует эти сети — неизвестно." : state.progress === 3 ? "Она входит в комплекс и контролирует именно те сети, которые связаны с рисками." : "";
  }
  function updateTraining() {
    const item = trainingItem();
    if (refs.samples) refs.samples.forEach((control, index) => control.setAttribute("aria-pressed", String(index === state.example)));
    refs.training.replaceChildren(el("strong", "", item.question), el("p", "", "Ответ: " + item.answer));
  }
  function buildExamples() {
    const root = $("stageWorkspace"), list = el("div", "training-selector");
    const controls = ["Путь длины 1", "Путь длины 2", "Путь длины 3", "Агрегация", "Вопрос со сложным условием"].map((label, index) => {
      const control = button(label, "training-choice", () => { stop(); state.example = index; state.fact = null; $("mappingDetail").hidden = true; update(); });
      list.appendChild(control); return control;
    }); root.appendChild(list); buildGraph(); refs.samples = controls;
  }
  function buildDatasetResults() {
    const root = $("stageWorkspace"), composition = el("section", "occ-composition");
    composition.appendChild(el("h3", "", "Состав датасета для обучения OCC-RAG"));
    const parts = [
      { label: "Single-hop", count: "2,78 млн", tokens: "7,8 млрд", share: 85.5, tone: "single" },
      { label: "Multi-hop с ответом", count: "428 238", tokens: "250 млн", share: 13.2, tone: "multi" },
      { label: "Multi-hop без ответа", count: "43 333", tokens: "18 млн", share: 1.3, tone: "abstain" },
    ];
    const stack = el("div", "occ-stack");
    stack.setAttribute("role", "img");
    stack.setAttribute("aria-label", "Доли пар вопрос–ответ: single-hop 85,5%, multi-hop с ответом 13,2%, без ответа 1,3%.");
    parts.forEach((part) => {
      const segment = el("div", "occ-segment occ-" + part.tone, part.share > 2 ? part.share.toLocaleString("ru-RU") + "%" : "");
      variable(segment, "--share", part.share); segment.title = part.label + ": " + part.share + "%"; stack.appendChild(segment);
    });
    composition.appendChild(stack);
    const table = el("table", "occ-table"), head = el("thead"), heading = el("tr");
    ["Тип данных", "Пары вопрос–ответ", "Токены", "Доля пар"].forEach((label) => heading.appendChild(el("th", "", label)));
    head.appendChild(heading); table.appendChild(head);
    const body = el("tbody");
    parts.forEach((part) => {
      const row = el("tr"), label = el("th", "", part.label); label.scope = "row";
      label.appendChild(el("small", "", part.tone === "single" ? "" : "На основе графов Wikontic")); row.appendChild(label);
      [part.count, part.tokens, part.share.toLocaleString("ru-RU") + "%"].forEach((value) => row.appendChild(el("td", "", value)));
      body.appendChild(row);
    });
    table.appendChild(body); const tableScroll = el("div", "occ-table-scroll"); tableScroll.appendChild(table); composition.appendChild(tableScroll);
    root.appendChild(composition);
    const results = el("section", "occ-results");
    results.appendChild(el("h3", "", "Данные, полученные с помощью Wikontic, последовательно повышают метрики на бенчмарках"));
    const charts = el("div", "occ-benchmarks");
    const variants = ["SH only", "+ MH SC", "+ MH MC"];
    [
      { name: "HotpotQA", metric: "In-Acc", values: [43.2, 51.2, 57.5] },
      { name: "TAT-QA", metric: "F1", values: [72.1, 75.5, 73.9] },
      { name: "MuSiQue", metric: "In-Acc", values: [11.2, 21.1, 34.8] },
      { name: "ConFiQA", metric: "In-Acc", values: [58.5, 71.9, 71.7] },
    ].forEach((benchmark) => {
      const card = el("section", "occ-benchmark"), title = el("div", "occ-benchmark-heading");
      title.append(el("h4", "", benchmark.name), el("span", "", benchmark.metric), el("span", "occ-gain", "+" + (benchmark.values[2] - benchmark.values[0]).toFixed(1) + " п.п."));
      card.appendChild(title);
      benchmark.values.forEach((value, index) => {
        const row = el("div", "occ-bar-row"), track = el("div", "occ-track"), bar = el("div", "occ-bar occ-" + ["single", "multi", "abstain"][index]);
        variable(bar, "--value", value + "%"); track.appendChild(bar);
        row.append(el("span", "", variants[index]), track, el("strong", "", value.toFixed(1))); card.appendChild(row);
      }); charts.appendChild(card);
    });
    results.appendChild(charts);
    root.appendChild(results);
  }
  function update() {
    if (state.step <= 3 || state.step === 6 || state.step === 7) updateGraph();
    else if (state.step === 4 || state.step === 5) updateAnswer();
  }
  function run() {
    clearTimeout(timer); timer = null;
    if (!state.animating || document.hidden) return;
    let advance, delay = 2200;
    if (state.step === 0 && state.extracted < 8) advance = () => { state.extracted++; };
    else if (state.step === 1 && state.typed < D.rawNodes.length) { advance = () => { state.typed++; }; delay = 280; }
    else if (state.step === 1 && state.correction < changes.length) { advance = () => { state.correction++; }; delay = 1700; }
    else if (state.step === 1 && state.checked < 8) { advance = () => { state.checked++; }; delay = 360; }
    else if (state.step === 2 && !state.merged) { advance = () => { state.merged = true; }; delay = 1600; }
    else if (state.step === 5 && state.progress < 3) { advance = () => { state.progress++; }; delay = 1800; }
    else if (state.step === 6 && !state.structure && state.hops < 3) { advance = () => { state.hops++; }; delay = 4300; }
    else if (state.step === 6 && state.structure < 2) { advance = () => { state.structure++; }; delay = 4300; }
    if (!advance) { state.animating = false; return; }
    timer = setTimeout(() => { timer = null; advance(); update(); if (state.step === 0) flyFact(); run(); }, delay);
  }
  function navigation() {
    $("chapterNav").replaceChildren();
    const chapter = D.steps[state.step].chapter;
    D.chapters.forEach((item, index) => {
      const control = button(item.title, "chapter-button", () => go(item.start));
      if (chapter === index) control.setAttribute("aria-current", "step"); $("chapterNav").appendChild(control);
    });
    const current = D.chapters[chapter];
    $("previousStep").disabled = state.step === current.start;
    const label = state.step === current.end ? "Начать раздел заново: " + current.title : "Следующий этап";
    $("nextStep").setAttribute("aria-label", label); $("nextStep").title = label;
    $("stageTitle").textContent = D.steps[state.step].title; $("stageDescription").textContent = D.steps[state.step].description; $("stageDescription").hidden = !D.steps[state.step].description;
  }
  function go(index) {
    if (state) stop();
    state = { step: index, extracted: 1, typed: index > 1 ? 12 : 0, correction: index > 1 ? 3 : 0,
      checked: index > 1 ? 8 : 0, merged: index >= 3, progress: 0, hops: 1, structure: 0, example: 0, fact: null, animating: true };
    if (reduced()) { state.extracted = 8; state.typed = 12; state.correction = 3; state.checked = 8; state.merged = true; state.progress = 3; state.structure = index === 6 ? 2 : 0; state.animating = false; }
    navigation(); $("stageWorkspace").replaceChildren(); $("mappingDetail").hidden = true;
    if (index <= 3 || index === 6) buildGraph(); else if (index <= 5) buildAnswer(); else if (index === 7) buildExamples(); else buildDatasetResults();
    update(); if (index === 0) flyFact(); run();
  }
  function move(direction) {
    const chapter = D.chapters[D.steps[state.step].chapter];
    if (direction < 0 && state.step === chapter.start) return;
    go(direction > 0 && state.step === chapter.end ? chapter.start : state.step + direction);
  }
  $("previousStep").addEventListener("click", () => move(-1)); $("nextStep").addEventListener("click", () => move(1));
  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input, textarea, select, button, a, [role='button'], [contenteditable]")) return;
    if (event.key === "ArrowRight") { event.preventDefault(); move(1); }
    if (event.key === "ArrowLeft") { event.preventDefault(); move(-1); }
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) { clearTimeout(timer); timer = null; } else if (state.animating) run(); });
  go(0);
})();
