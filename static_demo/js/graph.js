// Построение графов на vis-network: граф документа, локальный подграф QA,
// единый граф по всему корпусу. Цвет узла = «ведро» верхнеуровневого типа
// из онтологии, построенной AutoOntic (см. js/data.js -> ontology).
(function () {
  "use strict";

  const DATA = window.DEMO_DATA || { ontology: { rawTypeToCanonical: {}, canonicalToRoot: {} }, allTriplets: [] };
  const ONTO = DATA.ontology;
  const ALL_TRIPLETS = DATA.allTriplets;

  // AIRI palette; keep these canvas colors aligned with css/style.css.
  const BUCKET_COLOR = {
    person: "#92C7FF",
    org: "#D1A684",
    location: "#2FBEAD",
    other: "#909393",
  };
  const BUCKET_LABEL = {
    person: "Физическое лицо",
    org: "Юридическое лицо",
    location: "Локация",
    other: "Прочие атрибуты",
  };
  const STATEMENT_COLOR = "#E8D5C4";

  function rootForRawType(rawType) {
    const canonical = ONTO.rawTypeToCanonical[rawType];
    if (!canonical) return null;
    return ONTO.canonicalToRoot[canonical] || null;
  }

  function bucketForRoot(root) {
    if (root === "Физическое лицо") return "person";
    if (root === "Юридическое лицо") return "org";
    if (root === "Локация") return "location";
    return "other";
  }

  // entity -> {type, bucket}, вычисляется один раз по всему корпусу,
  // чтобы цвет сущности был одинаковым на всех графах демо.
  const ENTITY_INFO = (function buildEntityInfo() {
    const counts = {}; // entity -> {type -> n}
    function note(name, type) {
      if (!name) return;
      counts[name] = counts[name] || {};
      if (type) counts[name][type] = (counts[name][type] || 0) + 1;
    }
    ALL_TRIPLETS.forEach((t) => {
      note(t.subject, t.subjectType);
      note(t.object, t.objectType);
    });
    const info = {};
    Object.keys(counts).forEach((name) => {
      const types = counts[name];
      let bestType = null, bestN = -1;
      Object.keys(types).forEach((ty) => {
        if (types[ty] > bestN) { bestN = types[ty]; bestType = ty; }
      });
      const root = rootForRawType(bestType);
      info[name] = { type: bestType, root, bucket: bucketForRoot(root) };
    });
    return info;
  })();

  function entityBucket(name) {
    return (ENTITY_INFO[name] && ENTITY_INFO[name].bucket) || "other";
  }

  function truncate(s, n) {
    if (!s) return s;
    return s.length > n ? s.slice(0, n - 1) + "…" : s;
  }

  function qualifiersText(qualifiers) {
    if (!qualifiers || !qualifiers.length) return "";
    return qualifiers.map((q) => `${q.relation}: ${q.object}`).join("\n");
  }

  function escapeTitle(value) {
    return window.DemoTypography.format(value).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  // Keep the main triplet edge and attach qualifiers to a statement diamond.
  function buildElements(triplets, opts) {
    opts = opts || {};
    const highlight = new Set(opts.highlightEntities || []);
    const nodesMap = new Map();
    const edges = [];
    const degree = new Map();
    const entityIds = new Set(opts.entityInfo?.keys());
    for (const t of triplets) {
      entityIds.add(t.subject);
      entityIds.add(t.object);
      for (const q of t.qualifiers || []) entityIds.add(q.object);
    }
    const edgeFont = { face: "Inter", color: "#909393", size: 14, mod: "400", strokeWidth: 0, align: "top" };
    const qualifierColor = { color: "#BDBDBD" };

    function bump(name) { degree.set(name, (degree.get(name) || 0) + 1); }

    function ensureEntityNode(name) {
      if (nodesMap.has(name)) return;
      const bucket = entityBucket(name);
      const custom = opts.entityInfo && opts.entityInfo.get(name);
      const info = custom || ENTITY_INFO[name];
      const label = custom && custom.label || name;
      const color = custom && custom.color || BUCKET_COLOR[bucket];
      nodesMap.set(name, {
        id: name,
        label: truncate(window.DemoTypography.format(label), 26),
        title: escapeTitle(info && info.type ? `${label}\n(${info.type})` : label),
        shape: "dot",
        color: { background: color, border: color },
        font: { face: "Inter", color: "#FFFFFF", size: 14, mod: "400" },
        __bucket: bucket,
      });
    }

    triplets.forEach((t, i) => {
      ensureEntityNode(t.subject);
      ensureEntityNode(t.object);
      bump(t.subject);
      bump(t.object);

      edges.push({
        __factId: t.id, from: t.subject, to: t.object, arrows: "to", label: window.DemoTypography.format(t.relation),
        color: { color: "#066D74" }, font: edgeFont, smooth: { type: "dynamic" },
      });
      if (!t.qualifiers?.length) return;

      const statementId = "st:" + (t.id ?? i);
      let stId = statementId;
      for (let suffix = 1; entityIds.has(stId) || nodesMap.has(stId); suffix++) {
        stId = statementId + ":" + suffix;
      }
      nodesMap.set(stId, {
        id: stId,
        label: window.DemoTypography.format(t.relation),
        title: escapeTitle(`${opts.entityInfo?.get(t.subject)?.label || t.subject} — ${t.relation} → ${opts.entityInfo?.get(t.object)?.label || t.object}\n${qualifiersText(t.qualifiers)}`),
        shape: "diamond",
        size: 11,
        color: { background: STATEMENT_COLOR, border: STATEMENT_COLOR },
        font: { face: "Inter", color: "#FFFFFF", size: 14, mod: "400", strokeWidth: 3, strokeColor: "#161C27" },
        __isStatement: true,
        __factId: t.id,
        __endpoints: [t.subject, t.object],
      });
      for (const endpoint of new Set([t.subject, t.object])) {
        edges.push({ __factId: t.id, from: endpoint, to: stId, dashes: true, width: 1, color: qualifierColor });
      }
      for (const q of t.qualifiers) {
        ensureEntityNode(q.object);
        edges.push({
          __factId: t.id, from: stId, to: q.object, label: window.DemoTypography.format(q.relation),
          arrows: "to", dashes: true, width: 2, color: qualifierColor, font: edgeFont,
        });
      }
    });

    if (opts.entityInfo) opts.entityInfo.forEach((_info, id) => ensureEntityNode(id));
    const nodes = Array.from(nodesMap.values()).map((n) => {
      if (n.__isStatement) return n;
      const d = degree.get(n.id) || 1;
      n.size = Math.min(10 + d * 2.2, 34);
      if (opts.personal) {
        const color = highlight.has(n.id) ? "#2FBEAD" : BUCKET_COLOR.other;
        n.color = { background: color, border: color };
        const liveType = triplets.find((t) => t.subject === n.id || t.object === n.id);
        const type = liveType && (liveType.subject === n.id ? liveType.subjectType : liveType.objectType);
        n.title = escapeTitle(type ? `${n.id}\n(${type})` : n.id);
      }
      if (highlight.has(n.id)) {
        n.color = { background: n.color.background, border: "#ffffff" };
        n.borderWidth = 3;
      }
      return n;
    });

    if (opts.stableEdges) {
      const edgeCounts = new Map();
      for (const edge of edges) {
        const key = JSON.stringify([edge.__factId, edge.from, edge.to, edge.label]);
        const count = edgeCounts.get(key) || 0;
        edge.id = count ? key + ":" + count : key;
        edgeCounts.set(key, count + 1);
      }
    }
    return { nodes, edges };
  }

  function renderNetwork(container, triplets, opts) {
    opts = opts || {};
    if (container.__visHandle) {
      container.__visHandle.network.destroy();
      container.__visHandle = null;
    }
    container.innerHTML = "";
    const { nodes, edges } = buildElements(triplets, opts);
    const nodesDS = new vis.DataSet(nodes);
    const edgesDS = new vis.DataSet(edges);
    const originalColor = new Map(nodes.map((n) => [n.id, n.color.background]));

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const network = new vis.Network(container, { nodes: nodesDS, edges: edgesDS }, {
      autoResize: true,
      physics: {
        enabled: true,
        solver: "forceAtlas2Based",
        forceAtlas2Based: { gravitationalConstant: -80, centralGravity: 0.005, springLength: 140, springConstant: 0.04, damping: 0.3, avoidOverlap: 0.8 },
        minVelocity: 0.05,
        maxVelocity: 12,
        stabilization: { iterations: 160 },
      },
      interaction: { hover: true, tooltipDelay: 80, zoomView: true, dragView: true },
      edges: { smooth: { type: "continuous" }, chosen: { label: false }, color: { color: "#066D74", highlight: "#2FBEAD", hover: "#84E0D5", inherit: false } },
      nodes: { borderWidth: 2, chosen: { label: false }, color: { highlight: { background: "#2FBEAD", border: "#84E0D5" }, hover: { background: "#2FBEAD", border: "#84E0D5" } } },
    });

    if (document.fonts) document.fonts.load('400 14px Inter', nodes.map((n) => n.label).join(" ")).then(() => {
      if (container.__visHandle && container.__visHandle.network === network) network.redraw();
    });

    // Keep spring/repulsion physics available after the initial layout, so
    // nodes respond naturally to dragging instead of becoming fixed in place.
    if (reduceMotion) network.once("stabilizationIterationsDone", () => {
      if (container.__visHandle && container.__visHandle.network === network) network.setOptions({ physics: false });
    });

    // hover spotlight: тускнеют все, кроме наведённого узла и его соседей
    network.on("hoverNode", (p) => {
      const keep = new Set([p.node, ...network.getConnectedNodes(p.node)]);
      nodesDS.forEach((n) => {
        nodesDS.update({ id: n.id, color: { background: keep.has(n.id) ? originalColor.get(n.id) : "#005A60" } });
      });
    });
    network.on("blurNode", () => {
      nodesDS.forEach((n) => nodesDS.update({ id: n.id, color: { background: originalColor.get(n.id) } }));
    });

    if (opts.onNodeClick || opts.onEdgeClick) {
      network.on("click", (p) => {
        if (p.nodes && p.nodes.length) { if (opts.onNodeClick) opts.onNodeClick(p.nodes[0], nodesDS.get(p.nodes[0])); }
        else if (p.edges && p.edges.length && opts.onEdgeClick) opts.onEdgeClick(edgesDS.get(p.edges[0]).__factId);
        else if (opts.onNodeClick) opts.onNodeClick(null);
      });
    }

    const handle = { network, nodesDS, edgesDS, originalColor };
    container.__visHandle = handle;
    return handle;
  }

  // Локальный подграф для QA: триплеты, где subject/object входит в
  // highlightEntities, плюс их прямые соседи (1 hop).
  function computeLocalSubgraph(highlightEntities, hops) {
    hops = hops || 1;
    let frontier = new Set(highlightEntities);
    const picked = [];
    const pickedIds = new Set();

    for (let h = 0; h <= hops; h++) {
      const nextFrontier = new Set();
      ALL_TRIPLETS.forEach((t) => {
        if (frontier.has(t.subject) || frontier.has(t.object)) {
          if (!pickedIds.has(t.id)) {
            pickedIds.add(t.id);
            picked.push(t);
          }
          nextFrontier.add(t.subject);
          nextFrontier.add(t.object);
        }
      });
      frontier = nextFrontier;
    }
    return picked;
  }

  window.GraphKit = {
    BUCKET_COLOR, BUCKET_LABEL, STATEMENT_COLOR,
    entityBucket, rootForRawType, bucketForRoot,
    buildElements, renderNetwork, computeLocalSubgraph,
  };
})();
