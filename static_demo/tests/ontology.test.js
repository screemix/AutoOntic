// Run with: node tests/ontology.test.js
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const vm = require('node:vm');
const { fixture } = require('./helpers/dom');
const root = resolve(__dirname, '..');

function setup(search = '') {
  const events = {};
  const f = fixture({ page: 'ontology.html', scripts: ['js/ontology-data.js', 'js/ontology.js'], globalName: 'ONTOLOGY_DATA',
    setup(context) {
      context.URLSearchParams = URLSearchParams;
      context.window.location = { pathname: '/ontology.html', search, assign() { assert.fail('Unexpected navigation fallback'); } };
      context.window.history = { pushState(_state, _title, path) { context.window.location.search = path.includes('?') ? '?' + path.split('?')[1] : ''; } };
      context.window.addEventListener = (name, action) => { events[name] = action; };
    } });
  f.choose = (id) => { f.ids.ontologyCorpus.value = id; f.ids.ontologyCorpus.fire('change'); };
  f.tab = (name) => f.ids['ontologyTab-' + name].click();
  f.events = events;
  return f;
}
function walk(node) { return [node, ...(node.children || []).flatMap(walk)]; }

test('saved snapshots have complete counts, type labels, relation mappings and constraints', () => {
  const f = setup();
  assert.deepEqual(Object.keys(f.data), ['business', 'bie', 'mine']);
  assert.equal(f.data.bie.metrics.numTriplets, 797);
  assert.equal(f.data.mine.metrics.numTriplets, 4714);
  for (const corpus of Object.values(f.data)) {
    const m = corpus.metrics;
    assert.equal(Object.keys(corpus.rawTypes).length, m.qualityMetrics.types.numRaw);
    assert.equal(Object.keys(corpus.rawRelations).length, m.qualityMetrics.relations.numRaw);
    assert.equal(corpus.canonicalRelations.length, m.numCanonicalRelations);
    assert.equal(corpus.constraints.length, m.numRelationConstraints);
    const nodes = walk(corpus.hierarchyTree).filter((node) => !node.virtual && !node.group);
    assert.equal(nodes.length, m.numCanonicalTypes);
    assert.equal(new Set(nodes.map((node) => node.id)).size, nodes.length);
    const labels = new Set(nodes.map((node) => node.label));
    const relationLabels = new Set(corpus.canonicalRelations.map((row) => row.canonical));
    for (const constraint of corpus.constraints) {
      assert.ok(relationLabels.has(constraint.relation));
      assert.ok(constraint.confidence >= 0 && constraint.confidence <= 1);
      if (corpus.id !== 'business') {
        assert.ok(labels.has(constraint.domain)); assert.ok(labels.has(constraint.range));
        assert.equal(constraint.confidence, constraint.support / constraint.total);
      }
    }
    for (const strength of ['hard', 'soft', 'hint']) assert.equal(corpus.constraints.filter((row) => row.strength === strength).length, m.numConstraintsByStrength[strength]);
  }
});

test('corpus chooser opens separate details and direct corpus URLs work', () => {
  const f = setup();
  assert.equal(f.ids.ontologyChooser.hidden, false);
  assert.equal(f.ids.ontologyDetail.hidden, true);
  assert.equal(f.ids.ontologyCatalog.children.length, 3);
  f.ids.ontologyCatalog.children[1].click();
  assert.equal(f.context.window.location.search, '?corpus=bie');
  assert.equal(f.ids.ontologyChooser.hidden, true);
  assert.match(f.ids.ontologyTitle.textContent, /BIE/);
  assert.equal(f.ids.ontologyTitle.focused, true);
  const direct = setup('?corpus=mine');
  assert.match(direct.ids.ontologyTitle.textContent, /MINE/);
});

test('all corpora keep hierarchy and constraints with no data mutation', () => {
  const f = setup('?corpus=business');
  const original = JSON.stringify(f.data);
  for (const id of ['business', 'bie', 'mine']) {
    f.choose(id); const corpus = f.data[id];
    assert.equal(f.ids.ontologyExplorer.attributes['data-corpus'],id);
    assert.equal(f.ids['ontologyTab-after'].attributes['aria-selected'],'true');
    f.tab('constraints');
    assert.equal(f.ids.constraintsTable.children[1].children.length,corpus.constraints.length);
  }
  assert.equal(JSON.stringify(f.data),original);
});

test('constraint filters/search work and corpus switches reset old query, filters and tab', () => {
  const f = setup('?corpus=bie'); f.tab('constraints');
  const filters = f.ids.strengthFilters.children.map((label) => label.children[0]);
  for (const checkbox of filters.slice(1)) { checkbox.checked = false; checkbox.fire('change'); }
  assert.equal(f.ids.constraintsTable.children[1].children.length, 31);
  f.ids.constraintSearch.value = 'relation that does not exist'; f.ids.constraintSearch.fire('input');
  assert.equal(f.ids.constraintsTable.children[1].children.length, 1);
  assert.match(f.ids.constraintsTable.textContent, /Ограничения не найдены/);
  f.choose('mine');
  assert.equal(f.ids.constraintSearch.value, '');
  assert.equal(f.ids['ontologyTab-after'].attributes['aria-selected'], 'true');
  assert.ok(filters.every((checkbox) => checkbox.checked));
  f.tab('constraints');
  assert.equal(f.ids.constraintsTable.children[1].children.length, 937);
});

test('examples omit descriptions, overview statistics, legacy panels and fit buttons', () => {
  const f=setup('?corpus=business');
  for(const id of ['ontologyDescription','ontologySource','scorecard','ontologyTab-before','tab-before','treeFit','graphFit','relTable','typeTree','aggregationCallout','rawTypes','rawRelations','entityGraphStatus','constraintResultCount'])assert.equal(f.ids[id],undefined,id);
  assert.doesNotMatch(f.ids.ontologyCatalog.textContent,/Предприниматели|извлечённых фактов|105|797|4714/);
  assert.equal(f.ids['ontologyTab-after'].attributes['aria-selected'],'true');
  assert.ok(f.ids.hierarchySvg);assert.ok(f.ids.entityNetwork);
});

test('back navigation restores corpus/chooser and invalid IDs do not display stale data', () => {
  const f = setup('?corpus=mine'); f.context.window.location.search = ''; f.events.popstate();
  assert.equal(f.ids.ontologyChooser.hidden, false);
  f.context.window.location.search = '?corpus=bie'; f.events.popstate();
  assert.match(f.ids.ontologyTitle.textContent, /BIE/);
  f.context.window.location.search = '?corpus=__proto__'; f.events.popstate();
  assert.equal(f.ids.ontologyDetail.hidden, true);
  assert.match(f.ids.ontologyMessage.textContent, /не найден/);
});

test('keyboard tabs and old AutoOntic URL remain usable', () => {
  const f = setup('?corpus=business');
  f.ids['ontologyTab-after'].fire('keydown', { key: 'End' });
  assert.equal(f.ids['ontologyTab-constraints'].attributes['aria-selected'], 'true');
  let redirect;
  vm.runInNewContext(readFileSync(resolve(root, 'js/app.js'), 'utf8'), {
    document: { querySelectorAll() { return []; }, getElementById() { return { addEventListener() {} }; } },
    window: { location: { hash: '#autoontik', replace(path) { redirect = path; } }, addEventListener() {} },
  });
  assert.equal(redirect, 'ontology.html?corpus=business');
});
