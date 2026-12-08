(function () {
  "use strict";
  const translate = window.AutoOnticEnglish?.translate || (text => text);
  const D = window.AutoOnticDemo, $ = id => document.getElementById(id);
  let scene = 0, phase = 0, timer = null, due = 0, remaining = 0, pausedAnimations = [];
  function clear() { clearTimeout(timer); timer = null; }
  function reduced() { return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches; }
  function label() {
    $("autoBoard").setAttribute("data-substage", String(phase));
  }
  function schedule(delay) {
    clear(); if (document.hidden || phase >= D.scenes[scene].phases.length - 1 || reduced()) return;
    remaining = delay; due = Date.now() + delay;
    timer = setTimeout(() => {
      timer = null; phase++; label();
      const phases = D.scenes[scene].phases;
      if (phase < phases.length - 1) schedule(phases[phase+1].at - phases[phase].at);
    }, delay);
  }
  function open(index) {
    clear(); pausedAnimations = [];
    scene = Math.max(0, Math.min(D.scenes.length-1,index)); phase = 0;
    const item = D.scenes[scene], root = $("autoBoard");
    root.innerHTML = item.markup;
    root.setAttribute("data-scene", item.sourceId);
    root.setAttribute("role", "img"); root.setAttribute("aria-label", item.title + ". " + item.phases.map(part => part.text).filter(Boolean).join(". "));
    const element = root.querySelector ? root.querySelector(".ao-scene") : root;
    if (root.querySelectorAll) root.querySelectorAll("path.thread-draw").forEach(path => {
      path.style.setProperty("--path-length", String(path.getTotalLength()));
    });
    $("autoTitle").textContent = item.title; $("autoDescription").textContent = item.description; $("autoDescription").hidden = !item.description;
    $("autoPrevious").disabled = scene === 0;
    const next = scene === D.scenes.length-1 ? translate("Начать раздел AutoOntic заново") : translate("Следующий этап");
    if (window.AutoOnticEnglish) $("autoNext").textContent = next === translate("Начать раздел AutoOntic заново") ? "Restart" : "Next";
    $("autoNext").setAttribute("aria-label", next); $("autoNext").title = next;
    if (reduced()) phase = item.phases.length-1;
    label();
    void element.offsetWidth;
    requestAnimationFrame(() => element.classList.add("run"));
    if (phase < item.phases.length-1) schedule(item.phases[1].at);
  }
  $("autoPrevious").addEventListener("click", () => { if (scene > 0) open(scene-1); });
  $("autoNext").addEventListener("click", () => open((scene+1)%D.scenes.length));
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input, select, textarea, button, a, [contenteditable]")) return;
    if (event.key === "ArrowRight") { event.preventDefault(); open((scene+1)%D.scenes.length); }
    if (event.key === "ArrowLeft" && scene > 0) { event.preventDefault(); open(scene-1); }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (timer) { remaining = Math.max(0,due-Date.now()); clear(); }
      const root = $("autoBoard");
      pausedAnimations = root.getAnimations ? root.getAnimations({subtree:true}).filter(animation => animation.playState === "running") : [];
      pausedAnimations.forEach(animation => animation.pause());
    } else {
      pausedAnimations.forEach(animation => { if (animation.playState === "paused") animation.play(); }); pausedAnimations = [];
      if (phase < D.scenes[scene].phases.length-1) schedule(remaining);
    }
  });
  open(0);
})();
