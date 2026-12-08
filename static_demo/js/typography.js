(function () {
  "use strict";

  // Format display text only. Entity IDs, source records and URLs stay intact.
  function format(value) {
    return String(value)
      .replace(/[\t \u00a0\u202f]*·[\t \u00a0\u202f]*/g, " — ")
      .replace(/\s+([,.;:!?%…\)\]\}»])/g, "$1")
      .replace(/\n(?:[\t ]*\n){2,}/g, "\n\n")
      .replace(/(?<!\p{L})\p{Lu}{4,}(?!\p{L})/gu, (word) =>
        ["ОГРН", "ОГРНИП", "ЕГРЮЛ", "ЕГРИП", "HTTP", "HTTPS", "JSON", "HTML", "MINE", "HDBSCAN"].includes(word)
          ? word : word[0] + word.slice(1).toLowerCase());
  }

  window.DemoTypography = { format };

  function normalize(root) {
    if (root.nodeType === Node.TEXT_NODE) {
      if (root.parentElement && root.parentElement.closest("script, style, noscript, textarea")) return;
      const text = format(root.nodeValue);
      if (text !== root.nodeValue) root.nodeValue = text;
      return;
    }
    if (root.nodeType !== Node.ELEMENT_NODE || root.matches("script, style, noscript, textarea")) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) normalize(walker.currentNode);
  }

  function start() {
    normalize(document.body);
    new MutationObserver((records) => {
      records.forEach((record) => {
        if (record.type === "characterData") normalize(record.target);
        else record.addedNodes.forEach(normalize);
      });
    }).observe(document.body, { childList: true, characterData: true, subtree: true });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
