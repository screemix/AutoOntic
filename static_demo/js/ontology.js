(function () {
  "use strict";
  const translate = window.AutoOnticEnglish?.translate || ((text, values = {}) => text.replace(/\{(\w+)\}/g, (_, key) => values[key]));
  const DATA = window.ONTOLOGY_DATA, $ = (id) => document.getElementById(id);
  const tabs = ["after", "constraints"], strengths = ["hard", "soft", "hint"];
  const enabledStrengths = new Set(strengths), filters = new Map();
  let selected = null, rendered = new Set();
  function el(tag, className, text) {
    const node = document.createElement(tag); if (className) node.className = className;
    if (text !== undefined) node.textContent = text; return node;
  }
  function cells(row, values) {
    values.forEach((value) => { const cell = el("td"); if (typeof value === "string" || typeof value === "number") cell.textContent = String(value); else cell.appendChild(value); row.appendChild(cell); });
  }
  function table(id, headers) {
    const root = $(id); root.replaceChildren();
    const head = el("thead"), row = el("tr"); headers.forEach((label) => row.appendChild(el("th", "", label))); head.appendChild(row);
    const body = el("tbody"); root.append(head, body); return body;
  }
  function constraints() {
    if (!selected) return;
    const query = $("constraintSearch").value.trim().toLocaleLowerCase();
    const rows = selected.constraints.filter((constraint) => enabledStrengths.has(constraint.strength) && (!query || constraint.relation.toLocaleLowerCase().includes(query)));
    const body = table("constraintsTable", [translate("Отношение"), "Domain → Range", translate("Сила"), "Confidence", "Support"]);
    rows.forEach((constraint) => {
      const row = el("tr"), confidence = el("div", "conf-bar-wrap"), bar = el("div", "conf-bar"), fill = el("i");
      fill.style.width = `${Math.max(0, Math.min(1, constraint.confidence)) * 100}%`; bar.appendChild(fill);
      confidence.append(bar, el("span", "", constraint.confidence.toFixed(2)));
      const support = el("span", "", String(constraint.support));
      if (constraint.total !== undefined) support.title = translate("{support} из {total} фактов отношения", { support: constraint.support, total: constraint.total });
      cells(row, [el("span", "rel-name", constraint.relation), el("span", "type-tag", `${constraint.domain} → ${constraint.range}`), el("span", "strength-badge strength-" + constraint.strength, constraint.strength), confidence, support]);
      body.appendChild(row);
    });
    if (!rows.length) { const row = el("tr"), cell = el("td", "ontology-empty", translate("Ограничения не найдены. Измените запрос или фильтры.")); cell.colSpan = 5; row.appendChild(cell); body.appendChild(row); }
  }
  function renderTab(tab) {
    if (!selected || rendered.has(tab)) return;
    if (tab === "after" && window.OntologyExplorer) window.OntologyExplorer.mount(selected);
    if (tab === "constraints") constraints();
    rendered.add(tab);
  }
  function showTab(tab) {
    if (!tabs.includes(tab) || !selected) return;
    tabs.forEach((key) => {
      const active = key === tab, button = $("ontologyTab-" + key), panel = $("tab-" + key);
      button.classList.toggle("active", active); button.setAttribute("aria-selected", String(active)); button.tabIndex = active ? 0 : -1;
      panel.classList.toggle("active", active); panel.hidden = !active;
    });
    renderTab(tab);
  }
  function renderSelection(id) {
    if (window.OntologyExplorer) window.OntologyExplorer.dispose();
    selected = Object.prototype.hasOwnProperty.call(DATA, id) ? DATA[id] : null;
    $("ontologyChooser").hidden = Boolean(selected); $("ontologyDetail").hidden = !selected;
    $("ontologyMessage").textContent = id && !selected ? translate("Этот корпус не найден. Выберите один из доступных корпусов.") : "";
    document.title = selected ? `AutoOntic — ${selected.title}` : translate("AutoOntic — выбор корпуса");
    if (!selected) return;
    rendered = new Set();
    $("ontologyExplorer").setAttribute("data-corpus", id);
    $("ontologyCorpus").value = id; $("ontologyTitle").textContent = "AutoOntic — " + selected.title;
    $("constraintSearch").value = ""; enabledStrengths.clear();
    filters.forEach(({ input, badge }, strength) => { input.checked = true; enabledStrengths.add(strength); badge.textContent = strength; });
    ["constraintsTable"].forEach((key) => $(key).replaceChildren());
    showTab("after");
  }
  function readLocation() { renderSelection(new URLSearchParams(window.location.search).get("corpus") || ""); }
  function navigate(id) {
    const target = "ontology.html" + (id ? "?corpus=" + encodeURIComponent(id) : "");
    try { window.history.pushState(null, "", target); } catch (_) { window.location.assign(target); return; }
    renderSelection(id);
    const heading = $(selected ? "ontologyTitle" : "ontologyChooserTitle");
    heading.tabIndex = -1; heading.focus({ preventScroll: true });
    if (window.scrollTo) window.scrollTo({ top: 0, behavior: "smooth" });
  }
  function follow(link, id) {
    link.addEventListener("click", (event) => {
      if (event.defaultPrevented || event.button > 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault(); navigate(id);
    });
  }
  Object.values(DATA).forEach((corpus) => {
    const card = el("a", "ontology-card"); card.href = "ontology.html?corpus=" + corpus.id;
    card.append(el("h2", "", corpus.title), el("span", "ontology-card-link", translate("Открыть онтологию")));
    follow(card, corpus.id); $("ontologyCatalog").appendChild(card);
    const option = el("option", "", corpus.title); option.value = corpus.id; $("ontologyCorpus").appendChild(option);
  });
  strengths.forEach((strength) => {
    const label = el("label"), input = el("input"), badge = el("span", "strength-badge strength-" + strength, strength);
    input.type = "checkbox"; input.checked = true; input.setAttribute("aria-label", translate("Ограничения ") + strength);
    input.addEventListener("change", () => { if (input.checked) enabledStrengths.add(strength); else enabledStrengths.delete(strength); constraints(); });
    label.append(input, badge); $("strengthFilters").appendChild(label); filters.set(strength, { input, badge });
  });
  tabs.forEach((key, index) => {
    const button = $("ontologyTab-" + key); button.addEventListener("click", () => showTab(key));
    button.addEventListener("keydown", (event) => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = tabs.length - 1;
      if (next === undefined) return;
      event.preventDefault(); showTab(tabs[next]); $("ontologyTab-" + tabs[next]).focus();
    });
  });
  $("ontologyCorpus").addEventListener("change", (event) => navigate(event.target.value));
  $("constraintSearch").addEventListener("input", constraints);
  window.addEventListener("popstate", readLocation);
  readLocation();
})();
