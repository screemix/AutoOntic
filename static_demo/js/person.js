(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const form = $("personForm"), button = $("searchBtn"), status = $("searchStatus");
  let handle = null;
  let triplets = [];

  function setStatus(message, state) {
    status.textContent = message;
    status.className = "search-status " + (state || "");
  }

  async function api(path, options) {
    const response = await fetch(path, { ...options, signal: AbortSignal.timeout(20000) });
    const type = response.headers.get("Content-Type") || "";
    if (!type.includes("application/json")) throw new Error("Запустите сервер: python3 -m backend.server. Статический сервер не поддерживает поиск.");
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error || "Ошибка сервера. Повторите запрос.");
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function showNode(nodeId, graphNode) {
    const panel = $("personNodePanel");
    panel.replaceChildren();
    if (!nodeId || graphNode?.__isStatement) { panel.hidden = true; return; }
    panel.hidden = false;
    const close = document.createElement("button");
    close.className = "np-close"; close.textContent = "×";
    close.setAttribute("aria-label", "Закрыть связи узла");
    close.onclick = () => { panel.hidden = true; };
    const title = document.createElement("h5"); title.textContent = nodeId;
    panel.append(close, title);
    const related = triplets.filter((t) => t.subject === nodeId || t.object === nodeId || t.qualifiers.some((q) => q.object === nodeId));
    related.slice(0, 12).forEach((t) => {
      const row = document.createElement("div"); row.className = "np-row";
      const qualifiers = t.qualifiers.filter((q) => q.object === nodeId);
      row.textContent = qualifiers.length
        ? `${t.subject} — ${t.relation} → ${t.object} (${qualifiers.map((q) => q.relation).join(", ")})`
        : `${t.subject === nodeId ? "→" : "←"} ${t.relation}: ${t.subject === nodeId ? t.object : t.subject}`;
      panel.appendChild(row);
    });
  }

  function render(result) {
    triplets = result.triplets;
    $("personResult").hidden = false;
    $("resultTitle").textContent = result.person;
    $("personSummary").textContent = result.text;
    $("personSources").replaceChildren();
    result.sources.forEach((source) => {
      const url = new URL(source.url);
      if (!["http:", "https:"].includes(url.protocol)) return;
      const li = document.createElement("li"), a = document.createElement("a");
      a.textContent = source.title; a.href = url.href; a.target = "_blank"; a.rel = "noopener noreferrer";
      li.appendChild(a); $("personSources").appendChild(li);
    });
    if (!result.sources.length) $("personSources").textContent = "Поисковый API не вернул ссылки на источники.";
    $("personNodePanel").hidden = true;
    $("personFacts").replaceChildren();
    triplets.forEach((t) => {
      const row = document.createElement("div"); row.className = "fact-row";
      row.textContent = `${t.subject} — ${t.relation} → ${t.object}`;
      if (t.qualifiers.length) {
        const qualifiers = document.createElement("small");
        qualifiers.textContent = t.qualifiers.map((q) => `${q.relation}: ${q.object}`).join("; ");
        row.appendChild(qualifiers);
      }
      $("personFacts").appendChild(row);
    });
    if (!triplets.length) {
      if (handle) { handle.network.destroy(); handle = null; $("personGraph").__visHandle = null; }
      $("personGraph").textContent = "Подтверждённых связей не найдено. Попробуйте уточнить имя или компанию.";
      setStatus("Поиск завершён, но Wikontic не извлёк подходящих фактов.");
      return;
    }
    handle = window.GraphKit.renderNetwork($("personGraph"), triplets, {
      highlightEntities: result.highlightEntities, personal: true, onNodeClick: showNode,
    });
    setStatus(result.truncated ? "Показаны первые 1000 связанных фактов." : "");
  }

  async function watch(jobId) {
    sessionStorage.setItem("wikonticJob", jobId);
    let failures = 0;
    while (true) {
      let job;
      try { job = await api("/api/jobs/" + encodeURIComponent(jobId)); failures = 0; }
      catch (error) {
        if (error.status === 404) { sessionStorage.removeItem("wikonticJob"); throw error; }
        if (++failures >= 3) throw error;
        setStatus("Соединение прервано, повторное подключение…", "busy");
        await new Promise((resolve) => setTimeout(resolve, 3000));
        continue;
      }
      if (job.status === "error") { sessionStorage.removeItem("wikonticJob"); throw new Error(job.message); }
      if (job.status === "done") { sessionStorage.removeItem("wikonticJob"); render(job.result); return; }
      setStatus(job.message, "busy");
      await new Promise((resolve) => setTimeout(resolve, 1500));
    }
  }

  async function run(task) {
    button.disabled = true; form.setAttribute("aria-busy", "true");
    try { await task(); }
    catch (error) { setStatus(error.message || "Не удалось подключиться к серверу.", "error"); }
    finally { button.disabled = false; form.removeAttribute("aria-busy"); }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const person = $("personName").value.trim();
    if (person.length < 2) { setStatus("Введите имя человека.", "error"); return; }
    run(async () => {
      setStatus("Отправка запроса…", "busy");
      const job = await api("/api/person-search", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ person }) });
      await watch(job.id);
    });
  });

  if (location.protocol === "file:") {
    setStatus("Для поиска запустите python3 -m backend.server и откройте http://localhost:8000/person.html", "error");
    button.disabled = true;
  } else {
    const pending = sessionStorage.getItem("wikonticJob");
    if (pending) run(() => watch(pending));
    else api("/api/health").then((health) => {
      if (!health.configured) setStatus(health.errors.join("\n"), "error");
    }).catch((error) => setStatus(error.message, "error"));
  }
})();
