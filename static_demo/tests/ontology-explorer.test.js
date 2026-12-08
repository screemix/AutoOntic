const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const context = vm.createContext({window:{}});
for (const file of ['js/ontology-data.js','js/ontology-explorer-model.js']) vm.runInContext(readFileSync(resolve(__dirname,'..',file),'utf8'), context);
const data = context.window.ONTOLOGY_DATA, Model = context.window.OntologyExplorerModel;

test('exported graphs have resolved endpoints, real type IDs, qualifiers and source records', () => {
  for (const corpus of Object.values(data)) {
    const model = Model.create(corpus), graph = corpus.graph;
    assert.equal(graph.numInputFacts, corpus.metrics.numTriplets);
    assert.equal(graph.numResolvedFacts, graph.numInputFacts);
    assert.equal(graph.edges.length, graph.numResolvedFacts);
    assert.equal(new Set(graph.nodes.map(n=>n.id)).size,graph.nodes.length);
    graph.nodes.forEach(node => { assert.ok(node.label); assert.ok(node.types.length); node.types.forEach(id=>assert.ok(model.types.has(id))); });
    graph.edges.forEach(edge => { assert.ok(model.entities.has(edge.source)); assert.ok(model.entities.has(edge.target)); assert.ok(Array.isArray(edge.qualifiers)); assert.ok(edge.sourceRecord); });
  }
});

test('all corpus ontologies are circular and entity graphs use the Wikontic layout', () => {
  const defaults = Object.values(data).map(corpus=>Model.create(corpus).defaults);
  assert.ok(defaults.every(x=>x.hierarchy==='radial'));
  assert.ok(defaults.every(x=>x.graph==='force'));
});

test('type selection includes descendants and exactly the one-hop neighbor scope without mutating data', () => {
  for (const corpus of Object.values(data)) {
    const before = JSON.stringify(corpus), model = Model.create(corpus);
    assert.equal(model.subgraph(new Set()).nodes.length,0);
    const chosen = [...model.types.values()].find(type=>!type.group && model.subgraph(new Set([type.id]),400).nodes.length > 1);
    const ids = new Set([chosen.id]), result = model.subgraph(ids,400);
    const core = corpus.graph.nodes.filter(node=>node.types.some(id=>result.included.has(id)));
    const expected = new Set(core.map(node=>node.id));
    core.forEach(node=>model.adjacency.get(node.id).forEach(id=>expected.add(id)));
    assert.equal(result.total,expected.size);
    result.nodes.forEach(node=>{assert.ok(expected.has(node.id));assert.equal(node.core,node.types.some(id=>result.included.has(id)));});
    if (!result.truncated) assert.deepEqual(new Set(result.nodes.map(n=>n.id)),expected);
    const kept = new Set(result.nodes.map(n=>n.id));
    assert.deepEqual(result.edges.map(e=>e.id),corpus.graph.edges.filter(e=>kept.has(e.source)&&kept.has(e.target)).map(e=>e.id));
    assert.equal(JSON.stringify(corpus),before);
  }
});

test('any leaf can be selected, multi-selection unions subtrees and limits explicitly truncate', () => {
  for (const corpus of Object.values(data)) {
    const model=Model.create(corpus), leaves=[...model.types.keys()].filter(id=>!model.children.get(id)?.size && !model.types.get(id).group);
    leaves.forEach(id=>{const result=model.subgraph(new Set([id]),50);assert.ok(result.included.has(id));assert.ok(result.nodes.length<=50);});
    const all=new Set([...model.types.keys()].filter(id=>!model.types.get(id).group));
    const small=model.subgraph(all,50),large=model.subgraph(all,400);
    assert.equal(small.nodes.length,50);assert.equal(small.truncated,true);assert.ok(small.edges.length>0);
    assert.ok(large.nodes.length>small.nodes.length);assert.ok(large.nodes.length<=400);
    assert.deepEqual(model.subgraph(all,50).nodes.map(n=>n.id),small.nodes.map(n=>n.id));
  }
});

test('most specific selected ancestor controls entity grouping', () => {
  const model=Model.create(data.business);
  const result=model.subgraph(new Set(['legal_entity','edu_org']),400);
  const education=result.nodes.filter(node=>node.types.includes('edu_org'));
  assert.ok(education.length);
  assert.ok(education.every(node=>node.group==='edu_org'));
  assert.ok(result.included.has('edu_org'));
});
