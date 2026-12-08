(function () {
  "use strict";
  const translate = window.AutoOnticEnglish?.translate || ((text, values = {}) => text.replace(/\{(\w+)\}/g, (_, key) => values[key]));
  const d3 = window.d3, Model = window.OntologyExplorerModel;
  if (!d3 || !Model) return;
  const $ = id => document.getElementById(id);
  const palette = ["#2FBEAD", "#92C7FF", "#D1A684", "#84E0D5", "#E8D5C4", "#005A60"];
  let cleanup = null;
  function dispose() { if (cleanup) cleanup(); cleanup = null; }
  function mount(corpus) {
    dispose();
    const model = Model.create(corpus), selected = new Set(), expanded = new Set();
    const hierarchyMode = "radial";
    let limit = 150, hierarchyPositions = [], graphHandle = null;
    function initial(node, depth = 0) {
      if (model.types.size < 80 || depth < 1) expanded.add(node.id);
      (node.children || []).forEach(child => initial(child, depth + 1));
    }
    initial(corpus.hierarchyTree);
    $("graphNodeLimit").value = "150";
    $("typeSearch").value = ""; $("typeSearchResults").hidden = true; $("entityInspector").hidden = true;
    const color = id => id ? palette[[...selected].indexOf(id) % palette.length] : "#909393";
    const tree = viewport("hierarchySvg");
    $("hierarchySvg").setAttribute("data-layout", "radial");
    function viewport(id) {
      const svg = d3.select($(id)); svg.selectAll("*").remove();
      const layer = svg.append("g");
      const view = { svg, layer, width: 600, height: 560 };
      view.zoom = d3.zoom().scaleExtent([.025, 8]).extent(() => [[0, 0], [view.width, view.height]]).on("zoom", event => {
        layer.attr("transform", event.transform); svg.classed("is-zoomed-out", event.transform.k < .55);
      });
      svg.call(view.zoom).on("dblclick.zoom", null);
      view.resize = () => { view.width = Math.max(300, $(id).parentElement.clientWidth || 600); view.height = Math.max(100, $(id).parentElement.clientHeight || 560); svg.attr("viewBox", `0 0 ${view.width} ${view.height}`); };
      view.fit = () => {
        view.resize();
        const box = layer.node().getBBox(), k = Math.max(.025, Math.min(1.2, view.width / (box.width + 100), view.height / (box.height + 100)));
        svg.call(view.zoom.transform, d3.zoomIdentity.translate(view.width / 2 - (box.x + box.width / 2) * k, view.height / 2 - (box.y + box.height / 2) * k).scale(k));
      };
      view.resize(); return view;
    }
    function on(id, event, handler) { d3.select($(id)).on(event + ".ontology", handler); }
    function focusType(id) {
      const visited = new Set(), stack = [id];
      while (stack.length) { const current = stack.pop(); if (visited.has(current)) continue; visited.add(current); expanded.add(current); (model.parents.get(current) || []).forEach(parent => stack.push(parent)); }
      expanded.add(corpus.hierarchyTree.id); renderHierarchy(false);
      const target = hierarchyPositions.find(node => node.data.id === id);
      if (target) tree.svg.call(tree.zoom.transform, d3.zoomIdentity.translate(tree.width / 2 - target.px, tree.height / 2 - target.py).scale(1));
    }
    function select(id, focus = false) {
      if (selected.has(id)) selected.delete(id); else selected.add(id);
      $("entityInspector").hidden = true;
      if (focus) focusType(id); else renderHierarchy(false);
      renderGraph(); renderSearch();
    }
    function visible(node, path = "root") {
      return { ...node, path, children: expanded.has(node.id) ? (node.children || []).map((child, index) => visible(child, path + "/" + index)) : undefined };
    }
    function renderHierarchy(fit) {
      tree.resize(); tree.layer.selectAll("*").remove();
      const root = d3.hierarchy(visible(corpus.hierarchyTree));
      d3.tree().size([2 * Math.PI, Math.max(320, root.leaves().length * 12, root.height * 180)])(root);
      const layoutNodes = root.descendants();
      layoutNodes.forEach(node => { node.px = Math.sin(node.x) * node.y; node.py = -Math.cos(node.x) * node.y; });
      const included = model.descendants(selected);
      hierarchyPositions = layoutNodes;
      tree.layer.selectAll(".hierarchy-link").data(hierarchyPositions.filter(node => node.parent && !node.parent.data.virtual).map(node => ({source:node.parent,target:node}))).join("path")
        .attr("class", "hierarchy-link").attr("d", link => {
          const a = link.source, b = link.target;
          return hierarchyMode === "horizontal" ? `M${a.px},${a.py}C${(a.px+b.px)/2},${a.py} ${(a.px+b.px)/2},${b.py} ${b.px},${b.py}` : `M${a.px},${a.py}L${b.px},${b.py}`;
        });
      const nodes = tree.layer.selectAll(".hierarchy-type").data(hierarchyPositions.filter(node => !node.data.virtual), node => node.data.path).join("g")
        .attr("class", node => "hierarchy-type" + (selected.has(node.data.id) ? " is-selected" : included.has(node.data.id) ? " is-included" : "") + (node.data.synthesized ? " is-synthesized" : ""))
        .attr("data-type-id", node => node.data.id).attr("transform", node => `translate(${node.px},${node.py})`)
        .attr("tabindex", 0).attr("role", "button").attr("aria-label", node => node.data.label).attr("aria-pressed", node => String(selected.has(node.data.id)))
        .on("click", (event, node) => { if (!node.data.group) select(node.data.id); })
        .on("keydown", (event, node) => { if (["Enter", " "].includes(event.key)) { event.preventDefault(); if (!node.data.group) select(node.data.id); } });
      nodes.append("circle").attr("r", 7);
      nodes.append("text").attr("x", node => hierarchyMode === "radial" && node.x >= Math.PI ? -13 : 13).attr("y", 5)
        .attr("text-anchor", node => hierarchyMode === "radial" && node.x >= Math.PI ? "end" : "start")
        .attr("transform", node => hierarchyMode === "radial" ? `rotate(${node.x * 180 / Math.PI - 90 + (node.x >= Math.PI ? 180 : 0)})` : null)
        .text(node => { const max=hierarchyMode === "horizontal"?34:26; return node.data.label.length>max?node.data.label.slice(0,max-1)+"…":node.data.label; });
      nodes.append("title").text(node => [node.data.label, node.data.definition || "", (node.data.rawTypes || []).join(", ")].filter(Boolean).join("\n"));
      const toggles = nodes.filter(node => (node.data.children || model.types.get(node.data.id)?.children || []).length)
        .append("g").attr("class", "hierarchy-toggle").attr("transform", hierarchyMode === "radial" ? "translate(-10,-34)" : "translate(-34,-10)").attr("role", "button").attr("tabindex", 0)
        .attr("aria-label", node => (expanded.has(node.data.id) ? translate("Свернуть ") : translate("Развернуть ")) + node.data.label);
      function toggle(event, node) {
        event.stopPropagation(); if (expanded.has(node.data.id)) expanded.delete(node.data.id); else expanded.add(node.data.id); renderHierarchy(false);
      }
      toggles.on("click", toggle).on("keydown", (event, node) => { if (["Enter", " "].includes(event.key)) { event.preventDefault(); toggle(event, node); } });
      toggles.append("rect").attr("width", 20).attr("height", 20).attr("rx", 4);
      toggles.append("text").attr("x", 10).attr("y", 15).attr("text-anchor", "middle").text(node => expanded.has(node.data.id) ? "−" : "+");
      if (fit) tree.fit();
    }
    function renderSearch() {
      const query = $("typeSearch").value.trim().toLocaleLowerCase(), root = $("typeSearchResults"); root.replaceChildren(); root.hidden = !query;
      if (!query) return;
      const matches = [...model.types.values()].filter(node => !node.group && (node.label + " " + (node.rawTypes || []).join(" ")).toLocaleLowerCase().includes(query));
      matches.slice(0, 60).forEach(node => {
        const button = document.createElement("button"); button.type = "button"; button.className = "type-match"; button.textContent = node.label;
        button.setAttribute("data-type-id", node.id); button.setAttribute("aria-pressed", String(selected.has(node.id)));
        button.addEventListener("click", () => select(node.id, true)); root.appendChild(button);
      });
      if (!matches.length || matches.length > 60) { const text = document.createElement("p"); text.textContent = matches.length ? translate("Найдено {count}. Уточните запрос для остальных типов.", { count: matches.length }) : "Типы не найдены."; root.appendChild(text); }
    }
    function renderGraph() {
      const result = model.subgraph(selected, limit), host = $("entityNetwork");
      $("selectedTypeChips").replaceChildren(); $("entityLegend").replaceChildren(); $("entityInspector").hidden = true;
      const message = $("entityGraphMessage");
      message.textContent = selected.size && !result.nodes.length ? translate("Для выбранных типов сущности не найдены.") : result.truncated ? translate("Показана часть подграфа. Уточните выбор или увеличьте лимит.") : "";
      message.hidden = !message.textContent;
      $("clearTypes").disabled = !selected.size;
      ["graphZoomIn", "graphZoomOut"].forEach(id => { $(id).disabled = !result.nodes.length; });
      selected.forEach(id => {
        const chip = document.createElement("button"); chip.className = "selected-type-chip"; chip.type = "button";
        chip.textContent = model.types.get(id).label + " ×"; chip.style.borderColor = color(id); chip.setAttribute("aria-label", translate("Снять выбор: ") + model.types.get(id).label);
        chip.addEventListener("click", () => select(id)); $("selectedTypeChips").appendChild(chip);
      });
      if (!selected.size || !result.nodes.length) {
        if (graphHandle) { graphHandle.network.destroy(); graphHandle = null; host.__visHandle = null; }
        host.replaceChildren();
        return;
      }
      const entityInfo = new Map(result.nodes.map(node => [node.id, { label: node.label, type: node.types.map(id => model.types.get(id)?.label || id).join(", "), color: color(node.group) }]));
      const byEntity = new Map(result.nodes.map(node => [node.id, node])), byFact = new Map(result.edges.map(edge => [String(edge.id), edge]));
      const triplets = result.edges.map(edge => ({ id: edge.id, subject: edge.source, object: edge.target, relation: edge.label,
        qualifiers: (edge.qualifiers || []).map(q => ({relation:q.relation || q.relationLabel || translate("Уточнение"),object:q.object || q.value || ""})) }));
      function inspector(title, lines) {
        const root = $("entityInspector"); root.hidden = false; root.replaceChildren();
        const head = document.createElement("strong"); head.textContent = title; root.appendChild(head);
        lines.forEach(text => { const row = document.createElement("p"); row.textContent = text; root.appendChild(row); });
      }
      function inspectEdge(id) {
        const edge = byFact.get(String(id)); if (!edge) return;
        const qualifiers = (edge.qualifiers || []).map(q => `${q.relation || q.relationLabel || translate("Уточнение")}: ${q.object || q.value || ""}`);
        inspector(`${byEntity.get(edge.source).label} → ${edge.label} → ${byEntity.get(edge.target).label}`, [...qualifiers,
          translate("Источник: ") + Object.entries(edge.sourceRecord || {}).map(([key,value]) => `${({source_item_id:translate("Фрагмент"),source_task_name:translate("Задача"),source_essay_id:translate("Эссе"),source_essay_topic:translate("Тема"),document:translate("Документ")})[key] || key}: ${value}`).join(", ")]);
      }
      graphHandle = window.GraphKit.renderNetwork(host, triplets, { entityInfo, highlightEntities: result.nodes.filter(node => node.core).map(node => node.id),
        onNodeClick(id, graphNode) {
          if (!id) { $("entityInspector").hidden = true; return; }
          if (graphNode?.__isStatement) { inspectEdge(graphNode.__factId); return; }
          const node = byEntity.get(id);
          if (node) inspector(node.label, [translate("Типы: ") + entityInfo.get(id).type]);
          else inspector(id, []);
        }, onEdgeClick: inspectEdge });
      new Set(result.nodes.filter(node => node.group).map(node => node.group)).forEach(id => legend(model.types.get(id).label, color(id)));
      if (result.nodes.some(node => !node.core)) legend(translate("Связанные сущности других типов"), "#909393");
      if (triplets.some(item => item.qualifiers.length)) legend(translate("Факт с уточнениями"), "#E8D5C4", true);
      function legend(label, stroke, diamond) {
        const item = document.createElement("span"), swatch = document.createElement("i"); swatch.style.borderColor = stroke; swatch.style.background = stroke;
        if (diamond) { swatch.style.borderRadius = "0"; swatch.style.transform = "rotate(45deg)"; }
        item.appendChild(swatch); item.appendChild(document.createTextNode(label)); $("entityLegend").appendChild(item);
      }
    }
    on("typeSearch", "input", renderSearch);
    on("clearTypes", "click", () => { selected.clear(); $("entityInspector").hidden = true; renderHierarchy(false); renderGraph(); renderSearch(); });
    on("graphNodeLimit", "change", event => { limit = Number(event.target.value); renderGraph(); });
    on("treeZoomIn", "click", () => tree.svg.call(tree.zoom.scaleBy, 1.35));
    on("treeZoomOut", "click", () => tree.svg.call(tree.zoom.scaleBy, 1 / 1.35));
    on("graphZoomIn", "click", () => { if (graphHandle) graphHandle.network.moveTo({scale:graphHandle.network.getScale()*1.35}); });
    on("graphZoomOut", "click", () => { if (graphHandle) graphHandle.network.moveTo({scale:graphHandle.network.getScale()/1.35}); });
    d3.select(window).on("resize.ontologyExplorer", () => { renderHierarchy(true); if (graphHandle) graphHandle.network.redraw(); });
    cleanup = () => {
      d3.select(window).on("resize.ontologyExplorer", null); tree.svg.on(".zoom", null);
      if (graphHandle) { graphHandle.network.destroy(); graphHandle = null; $("entityNetwork").__visHandle = null; }
    };
    renderHierarchy(true); renderGraph();
  }
  window.OntologyExplorer = { mount, dispose };
})();
