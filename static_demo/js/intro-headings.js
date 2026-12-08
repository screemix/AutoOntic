(function () {
  "use strict";
  const headings = Array.from(document.querySelectorAll(".intro-method-title-text"));
  function fit() {
    const visible = headings.filter(heading => heading.clientWidth > 0);
    if (!visible.length) return;
    let size = 18;
    function applySize() {
      headings.forEach(heading => { heading.style.fontSize = size.toFixed(2) + "px"; });
    }
    applySize();
    size *= Math.min(1, ...visible.map(heading => heading.clientWidth / heading.scrollWidth));
    applySize();
    while (visible.some(heading => heading.scrollWidth > heading.clientWidth) && size > 1) {
      size = Math.max(1, size - 0.25);
      applySize();
    }
  }
  window.addEventListener("resize", fit);
  window.addEventListener("hashchange", fit);
  if (document.fonts) document.fonts.ready.then(fit);
  fit();
})();
