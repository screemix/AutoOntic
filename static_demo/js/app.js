(function () {
  "use strict";
  const views = Array.from(document.querySelectorAll(".view"));
  const sections = new Set(["intro", "dossiers"]);
  function goTo(target) {
    if (target === "autoontik") {
      window.location.replace("ontology.html?corpus=business");
      return;
    }
    if (!sections.has(target)) target = "intro";
    views.forEach((view) => view.classList.toggle("active", view.id === "view-" + target));
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (target === "dossiers") window.CorpusWorkspace.activate();
    else window.CorpusWorkspace.deactivate();
    window.SiteNavigation.update();
  }
  function readSection() { goTo(window.location.hash.slice(1)); }
  window.addEventListener("hashchange", readSection);
  readSection();
})();
