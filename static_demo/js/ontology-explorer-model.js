(function () {
  "use strict";
  const layouts = {
    business: { hierarchy: "radial", graph: "force" },
    bie: { hierarchy: "radial", graph: "force" },
    mine: { hierarchy: "radial", graph: "force" },
  };
  function create(corpus) {
    const types = new Map(), children = new Map(), parents = new Map();
    function visit(node, parent) {
      if (!node.virtual) {
        if (!types.has(node.id)) types.set(node.id, node);
        if (parent && !parent.virtual) {
          if (!children.has(parent.id)) children.set(parent.id, new Set()); children.get(parent.id).add(node.id);
          if (!parents.has(node.id)) parents.set(node.id, new Set()); parents.get(node.id).add(parent.id);
        }
      }
      (node.children || []).forEach(child => visit(child, node));
    }
    visit(corpus.hierarchyTree, null);
    const entities = new Map(corpus.graph.nodes.map(node => [node.id, node]));
    const adjacency = new Map(corpus.graph.nodes.map(node => [node.id, new Set()]));
    corpus.graph.edges.forEach(edge => { adjacency.get(edge.source).add(edge.target); adjacency.get(edge.target).add(edge.source); });
    function descendants(ids) {
      const seen = new Set(), stack = [...ids];
      while (stack.length) {
        const id = stack.pop(); if (seen.has(id) || !types.has(id)) continue;
        seen.add(id); (children.get(id) || []).forEach(child => stack.push(child));
      }
      return seen;
    }
    function groupFor(node, selected) {
      let frontier = [...node.types], visited = new Set();
      while (frontier.length) {
        const found = frontier.filter(id => selected.has(id)).sort(); if (found.length) return found[0];
        const next = [];
        frontier.forEach(id => { if (!visited.has(id)) { visited.add(id); (parents.get(id) || []).forEach(parent => next.push(parent)); } });
        frontier = next;
      }
      return null;
    }
    function subgraph(ids, limit = 150) {
      const selected = new Set([...ids].filter(id => types.has(id) && !types.get(id).group));
      const included = descendants(selected);
      const core = [...entities.values()].filter(node => node.types.some(id => included.has(id)));
      const order = (a, b) => adjacency.get(b).size - adjacency.get(a).size || a.localeCompare(b);
      const all = new Set(core.map(node => node.id));
      core.forEach(node => adjacency.get(node.id).forEach(id => all.add(id)));
      const cap = Math.max(1, Math.min(400, Math.floor(Number(limit) || 150)));
      const budget = core.length > cap ? Math.max(1, Math.floor(cap * .8)) : cap;
      const keep = new Set(core.map(node => node.id).sort(order).slice(0, budget));
      const neighborIds = new Set(); keep.forEach(id => adjacency.get(id).forEach(other => { if (!keep.has(other)) neighborIds.add(other); }));
      [...neighborIds].sort(order).slice(0, cap - keep.size).forEach(id => keep.add(id));
      const nodes = [...keep].map(id => ({ ...entities.get(id), core: entities.get(id).types.some(tid => included.has(tid)), group: groupFor(entities.get(id), selected) }));
      const edges = corpus.graph.edges.filter(edge => keep.has(edge.source) && keep.has(edge.target));
      return { nodes, edges, included, total: all.size, numCore: core.length, truncated: all.size > keep.size };
    }
    return { types, children, parents, entities, adjacency, descendants, subgraph, defaults: layouts[corpus.id] };
  }
  window.OntologyExplorerModel = { create, layouts };
})();
