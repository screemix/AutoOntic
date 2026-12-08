// Run with: node tests/corpus.test.js
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { fixture, descendants } = require('./helpers/dom');

function setup() {
  const networks = [];
  const f = fixture({ page: 'index.html', scripts: ['js/data.js', 'js/graph.js', 'js/corpus-model.js', 'js/corpus.js'],
    setup(context) {
      context.window.DemoTypography = { format: String };
      class DataSet {
        constructor(items) { this.items = new Map(items.map((item, i) => { const doc = { ...item, id: item.id ?? 'edge:' + i }; return [doc.id, doc]; })); }
        get(id) { return this.items.get(id); }
        forEach(fn) { [...this.items.values()].forEach(fn); }
        update(patch) { this.items.set(patch.id, { ...this.items.get(patch.id), ...patch }); }
      }
      class Network {
        constructor(host, data) { this.host = host; this.data = data; this.events = {}; this.camera = { x: 0, y: 0 }; this.selected = []; networks.push(this); }
        on(event, action) { this.events[event] = action; }
        once() {}
        redraw() {}
        destroy() { this.destroyed = true; }
        selectNodes(ids) { this.selected = ids; }
        unselectAll() { this.selected = []; }
        focus(id) { this.focused = id; }
        getConnectedNodes(id) {
          const nodes = [];
          this.data.edges.forEach((edge) => { if (edge.from === id) nodes.push(edge.to); if (edge.to === id) nodes.push(edge.from); });
          return nodes;
        }
      }
      context.vis = { DataSet, Network };
    } });
  return { ...f, networks, workspace: f.context.window.CorpusWorkspace, model: f.context.window.CorpusModel.create(f.context.window.DEMO_DATA), corpusData: f.context.window.DEMO_DATA };
}

test('one lazy graph workspace defaults to documents and retains camera/selection across modes', () => {
  const f = setup(); assert.equal(f.networks.length, 0);
  f.workspace.activate(); assert.equal(f.networks.length, 1);
  assert.match(f.ids.corpusGraphTitle.textContent, /документа/);
  assert.equal(f.ids.corpusDocumentSelect.children.length, 6);
  assert.equal(f.ids.corpusQuestionSelect.children.length, 5);
  const first = f.networks[0]; first.camera = { x: 150, y: -50 };
  f.ids['corpusTab-questions'].click(); assert.equal(f.networks.length, 2);
  f.ids['corpusTab-documents'].click(); assert.equal(f.networks.length, 2);
  assert.deepEqual(first.camera, { x: 150, y: -50 });
  assert.equal(first.host.hidden, false);
  assert.ok(!f.networks.some((network) => network.destroyed));
});

test('question sources open the exact dossier and selected question is preserved', () => {
  const f = setup(); f.workspace.activate(); f.ids['corpusTab-questions'].click();
  f.ids.corpusQuestionSelect.value = '1'; f.ids.corpusQuestionSelect.fire('change');
  assert.match(f.ids.corpusQuestionTitle.textContent, /Баранов/);
  const sources = f.ids.corpusQuestionSources.children;
  assert.equal(sources.length, 2);
  assert.match(sources[0].textContent, /Баранова/);
  sources[0].click();
  assert.equal(f.ids.corpusDocumentSelect.value, 'baranov');
  assert.equal(f.ids.corpusDocumentSelect.focused, true);
  f.ids['corpusTab-questions'].click();
  assert.equal(f.ids.corpusQuestionSelect.value, '1');
});

test('selected entity opens in corpus and source links return to its document', () => {
  const f = setup(); f.workspace.activate();
  const name = f.corpusData.documents[0].triplets[0].subject;
  f.networks[0].events.click({ nodes: [name] });
  assert.equal(f.ids.corpusInspector.hidden, false);
  assert.equal(f.ids.corpusNodeTitle.textContent, name);
  f.ids.corpusOpenInAll.click();
  assert.match(f.ids.corpusGraphTitle.textContent, /всего корпуса/);
  assert.equal(f.networks.at(-1).focused, name);
  assert.ok(f.ids.corpusNodeSources.children.length > 0);
  f.ids.corpusNodeSources.children[0].click();
  assert.equal(f.ids.corpusDocumentSelect.value, f.corpusData.documents[0].id);
  assert.equal(f.ids.corpusNodeTitle.textContent, name);
});

test('search handles empty results, preserves query, reveals hidden entity type and resets filters', () => {
  const f = setup(); f.workspace.activate(); f.ids['corpusTab-corpus'].click();
  f.ids.corpusEntitySearch.value = 'неизвестная сущность 987'; f.ids.corpusEntitySearch.fire('input');
  assert.match(f.ids.corpusSearchStatus.textContent, /Ничего не найдено/);
  f.ids.corpusEntitySearch.value = 'Ветров'; f.ids.corpusEntitySearch.fire('input');
  assert.ok(f.ids.corpusSearchResults.children.length > 0);
  const people = f.ids.corpusLegend.children[0]; people.click();
  assert.equal(people.attributes['aria-pressed'], 'false');
  f.ids.corpusSearchResults.children[0].click();
  assert.equal(people.attributes['aria-pressed'], 'true');
  f.ids['corpusTab-documents'].click(); f.ids['corpusTab-corpus'].click();
  assert.equal(f.ids.corpusEntitySearch.value, 'Ветров');
  f.ids.corpusResetFilters.click(); assert.equal(f.ids.corpusEntitySearch.value, '');
  assert.equal(f.ids.corpusSearchResults.children.length, 0);
});

test('source indexing is complete, statement sources resolve, and every dossier has source text', () => {
  const f = setup(), data = f.corpusData, model = f.model;
  assert.equal(model.sources(data.allTriplets).length, 6);
  for (let i = 0; i < data.qa.length; i++) {
    const info = model.question(i);
    assert.ok(info.sources.length > 0);
    assert.ok(info.sources.every((doc) => doc.triplets.some((fact) => info.facts.some((candidate) => candidate.id === fact.id))));
  }
  const qualified = data.allTriplets.find((fact) => fact.qualifiers.length);
  assert.equal(model.factsForNode('st:' + qualified.id)[0].id, qualified.id);
  f.workspace.activate();
  f.ids.corpusDocumentSelect.value = 'osg_music_center'; f.ids.corpusDocumentSelect.fire('change');
  assert.match(f.ids.corpusDocumentText.textContent, /Головная компания: STEEL RIVER/);
  assert.ok(f.corpusData.documents.every(doc => typeof doc.text === "string" && doc.text.trim()));
});


test('keyboard tabs are reachable and filtered graphs have no visible edges to hidden nodes', () => {
  const f = setup(); f.workspace.activate();
  f.ids['corpusTab-documents'].fire('keydown', { key: 'End' });
  assert.equal(f.ids['corpusTab-corpus'].attributes['aria-selected'], 'true');
  assert.equal(f.ids['corpusTab-corpus'].focused, true);
  const network = f.networks.at(-1);
  f.ids.corpusLegend.children[0].click();
  network.data.edges.forEach((edge) => {
    if (!edge.hidden) {
      assert.equal(network.data.nodes.items.get(edge.from).hidden, false);
      assert.equal(network.data.nodes.items.get(edge.to).hidden, false);
    }
  });
  f.ids['corpusTab-corpus'].fire('keydown', { key: 'Home' });
  assert.equal(f.ids['corpusTab-documents'].attributes['aria-selected'], 'true');
});
