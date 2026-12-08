(function () {
  "use strict";
  function create(data) {
    const documents = new Map(data.documents.map((doc) => [doc.id, doc]));
    const provenance = new Map();
    data.documents.forEach((doc) => doc.triplets.forEach((fact) => {
      if (!provenance.has(fact.id)) provenance.set(fact.id, new Set());
      provenance.get(fact.id).add(doc.id);
    }));
    const state = { mode: "documents", documentId: data.documents[0].id, questionIndex: 0, search: "", hiddenBuckets: new Set() };
    const questionCache = new Map();
    function sources(facts) {
      const ids = new Set();
      facts.forEach((fact) => (provenance.get(fact.id) || []).forEach((id) => ids.add(id)));
      return data.documents.filter((doc) => ids.has(doc.id));
    }
    function question(index) {
      if (questionCache.has(index)) return questionCache.get(index);
      const qa = data.qa[index], seeds = new Set(qa.highlightedEntities), picked = new Map();
      let frontier = seeds;
      for (let hop = 0; hop < 2; hop++) {
        const next = new Set();
        data.allTriplets.forEach((fact) => {
          if (!frontier.has(fact.subject) && !frontier.has(fact.object)) return;
          picked.set(fact.id, fact); next.add(fact.subject); next.add(fact.object);
        });
        frontier = next;
      }
      let supporting = data.allTriplets.filter((fact) => seeds.has(fact.subject) && seeds.has(fact.object));
      if (!supporting.length) supporting = data.allTriplets.filter((fact) => seeds.has(fact.subject) || seeds.has(fact.object));
      const result = { qa, facts: [...picked.values()], sources: sources(supporting) };
      questionCache.set(index, result); return result;
    }
    function factsForNode(id) {
      if (!id) return [];
      if (id.startsWith("st:")) return data.allTriplets.filter((fact) => "st:" + fact.id === id);
      return data.allTriplets.filter((fact) => fact.subject === id || fact.object === id || fact.qualifiers?.some((q) => q.object === id));
    }
    function context() {
      if (state.mode === "documents") return { key: "doc:" + state.documentId, facts: documents.get(state.documentId).triplets, highlights: [] };
      if (state.mode === "questions") return { key: "qa:" + state.questionIndex, facts: question(state.questionIndex).facts, highlights: question(state.questionIndex).qa.highlightedEntities };
      return { key: "corpus", facts: data.allTriplets, highlights: [] };
    }
    function search(query) {
      const normalize = (value) => value.toLowerCase().replace(/ё/g, "е");
      const q = normalize(query.trim());
      if (!q) return [];
      return [...new Set(data.allTriplets.flatMap((fact) => [fact.subject, fact.object]))].filter((name) => normalize(name).includes(q));
    }
    return { state, documents, sources, question, factsForNode, context, search };
  }
  window.CorpusModel = { create };
})();
