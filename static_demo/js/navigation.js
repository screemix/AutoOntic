(function () {
  "use strict";
  const sections = new Set(["intro", "dossiers", "autoontik"]);
  function mainPage() {
    const file = window.location.pathname.split("/").pop();
    return !file || file === "index.html";
  }
  function current() {
    if (mainPage()) { const section = window.location.hash.slice(1); return sections.has(section) ? section : "intro"; }
    return { "walkthrough.html": "wikontic", "person.html": "personal", "autoontic.html": "auto-method", "ontology.html": "autoontik" }[window.location.pathname.split("/").pop()];
  }
  function update() {
    const key = current();
    document.querySelectorAll(".global-nav a").forEach((link) => {
      if (link.getAttribute("data-nav") === key) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
  }
  function start() {
    document.querySelectorAll(".global-nav a, .global-brand").forEach((link) => {
      link.addEventListener("click", (event) => {
        if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0 || !mainPage()) return;
        const href = link.getAttribute("href");
        if (!href.startsWith("index.html#")) return;
        const section = href.split("#")[1];
        if (!sections.has(section)) return;
        // Keep the same document and its cached graphs, including at the '/' URL.
        event.preventDefault(); window.location.hash = section;
      });
    });
    update();
    const chosen = document.querySelector('.global-nav [aria-current="page"]');
    if (chosen && chosen.scrollIntoView) chosen.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  window.SiteNavigation = { update };
  window.addEventListener("hashchange", update);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
