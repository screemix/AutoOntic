(function () {
  "use strict";
  const translate = window.AutoOnticEnglish?.translate || (text => text);
  const desktop = window.matchMedia("(min-width:1100px) and (min-height:600px)");
  let scheduled = false;
  function fitBoard() {
    scheduled = false;
    const header = document.querySelector(".global-topbar");
    if (header) document.documentElement.style.setProperty("--demo-header", header.offsetHeight + "px");
    document.querySelectorAll(".auto-board").forEach(board => {
      const area = board.parentElement;
      const scale = desktop.matches || board.closest("dialog") ? Math.min(area.clientWidth / 1200, area.clientHeight / 660, 1.5) : 1;
      board.style.transform = scale === 1 ? "" : "scale(" + scale + ")";
      if (scale !== 1) board.style.left = Math.max(0, (area.clientWidth - 1200 * scale) / 2) + "px";
      else board.style.left = "";
    });
  }
  function schedule() {
    if (!scheduled) { scheduled = true; requestAnimationFrame(fitBoard); }
  }
  const dialog = document.createElement("dialog");
  dialog.className = "presentation-dialog walkthrough-page auto-page ontology-page";
  dialog.setAttribute("aria-label", translate("Развёрнутая визуализация"));
  const close = document.createElement("button"); close.className = "btn presentation-close";
  close.textContent = translate("Закрыть · Esc"); close.type = "button";
  close.addEventListener("click", () => dialog.close());
  dialog.appendChild(close); document.body.appendChild(dialog);
  let opened = null;
  function expand(panel, trigger) {
    const marker = document.createComment("presentation panel");
    panel.before(marker); opened = { panel, marker, trigger };
    panel.classList.add("presentation-content"); dialog.appendChild(panel);
    dialog.showModal(); close.focus(); schedule(); window.dispatchEvent(new Event("resize"));
  }
  dialog.addEventListener("close", () => {
    if (!opened) return;
    const { panel, marker, trigger } = opened; opened = null;
    marker.replaceWith(panel); panel.classList.remove("presentation-content");
    trigger.focus(); schedule(); window.dispatchEvent(new Event("resize"));
  });
  dialog.addEventListener("keydown", e => { if (e.key.startsWith("Arrow")) e.stopPropagation(); });
  function controls() {
    document.querySelectorAll(".intro-scene, .work-panel, .auto-stage, .explorer-hierarchy, .explorer-entities, .corpus-graph-frame, .person-page .graph-frame").forEach(panel => {
      if (panel.dataset.expandable) return;
      panel.dataset.expandable = "true";
      const button = document.createElement("button"); button.type = "button";
      button.className = "btn presentation-expand"; button.textContent = translate("Развернуть ↗");
      button.setAttribute("aria-label", translate("Развернуть визуализацию"));
      button.addEventListener("click", () => expand(panel, button)); panel.appendChild(button);
    });
  }
  controls();
  const observer = new ResizeObserver(schedule);
  const header = document.querySelector(".global-topbar"); if (header) observer.observe(header);
  document.querySelectorAll(".auto-scroll").forEach(node => observer.observe(node));
  window.addEventListener("resize", schedule); schedule();
})();
