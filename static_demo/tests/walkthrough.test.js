const { test } = require('node:test');
const assert = require('node:assert/strict');
const { fixture } = require('./helpers/dom');
function openStage(f, index) {
  const chapter = f.data.steps[index].chapter;
  f.ids.chapterNav.children[chapter].click();
  for (let i = f.data.chapters[chapter].start; i < index; i++) f.ids.nextStep.click();
}
function settle(f) { let count = 0; while (f.timers.size && count++ < 60) f.tick(); assert.equal(f.timers.size, 0); }
const nodes = f => f.all().filter(n => n.attributes['data-node-id']);
const edges = f => f.all().filter(n => n.attributes['data-fact-id']);
const edge = (f, id) => edges(f).find(n => n.attributes['data-fact-id'] === id);
const node = (f, id) => nodes(f).find(n => n.attributes['data-node-id'] === id);

test('merged extraction stage and arrow navigation stay within each section', () => {
  const f = fixture(); assert.equal(f.data.chapters[0].end - f.data.chapters[0].start + 1, 4);
  for (const [chapterIndex, chapter] of f.data.chapters.entries()) {
    f.ids.chapterNav.children[chapterIndex].click(); assert.equal(f.ids.previousStep.disabled, true);
    for (let i = chapter.start; i <= chapter.end; i++) {
      assert.equal(f.ids.stageTitle.textContent, f.data.steps[i].title);
      settle(f); assert.equal(f.ids.stageTitle.textContent, f.data.steps[i].title);
      if (i < chapter.end) f.ids.nextStep.click();
    }
    assert.match(f.ids.nextStep.attributes['aria-label'], /заново/);
    f.ids.nextStep.click(); assert.equal(f.ids.stageTitle.textContent, f.data.steps[chapter.start].title);
  }
});

test('all eight raw triplets form one undeduplicated graph and map both ways to source text', () => {
  const f = fixture();
  assert.equal(nodes(f).length, 12); assert.equal(edges(f).length, 8);
  assert.equal(f.all().find(n => n.className === 'pipeline-graph with-source').attributes.preserveAspectRatio, 'xMinYMid meet');
  assert.equal(edges(f).filter(n => n.attributes['aria-hidden'] === 'false').length, 1);
  assert.equal(f.all().filter(n => n.className === 'graph-flying-token').length, 3);
  settle(f);
  assert.equal(edges(f).filter(n => n.attributes['aria-hidden'] === 'false').length, 8);
  assert.equal(nodes(f).filter(n => n.attributes['aria-hidden'] === 'false').length, 12);
  assert.equal(edge(f, 'parking').attributes['data-source'], 'jk');
  assert.equal(edge(f, 'monitoring').attributes['data-source'], 'object');
  assert.equal(edge(f, 'risks').attributes['data-source'], 'nets');
  assert.equal(edge(f, 'networks').attributes['data-source'], 'networks');
  const phrase = f.all().find(n => n.attributes['data-source-facts'] === 'parking');
  phrase.click(); assert.match(f.ids.mappingDetail.textContent, /ЖК → содержит → подземный паркинг/);
  edge(f, 'monitoring').click(); assert.match(f.ids.mappingDetail.textContent, /Объект имеет в составе/);
  assert.equal(f.all().find(n => n.attributes['data-source-facts'] === 'monitoring').className, 'mapped-phrase is-selected');
  const shared = f.all().find(n => n.attributes['data-source-facts'] === 'year requirements');
  shared.click(); assert.match(f.ids.mappingDetail.textContent, /2024/);
  shared.click(); assert.match(f.ids.mappingDetail.textContent, /для объекта/);
  assert.equal(f.all().filter(n => n.className === 'candidate-card').length, 0);
});

test('ontology aligns extracted surface types before correcting relations or direction on the same SVG', () => {
  const f = fixture(); openStage(f, 1);
  const original = node(f, 'monitoring'), originalEdge = edge(f, 'networks');
  for (const item of f.data.rawNodes) {
    assert.ok(item.rawType);
    assert.equal(node(f, item.id).attributes['data-type'], item.rawType);
    assert.match(node(f, item.id).textContent, new RegExp(item.rawType));
  }
  assert.doesNotMatch(f.ids.stageWorkspace.textContent, /тип не определён/i);
  for (let i = 0; i < 12; i++) {
    assert.equal(edge(f, 'parking').attributes['data-relation'], 'содержит');
    assert.equal(edge(f, 'networks').attributes['data-source'], 'networks'); f.tick();
  }
  for (const item of f.data.rawNodes) {
    const expected = f.data.nodes.find(n => n.id === item.canonical).type;
    assert.equal(node(f, item.id).attributes['data-type'], expected);
    assert.equal(node(f, item.id).attributes['data-raw-type'], item.rawType);
    assert.match(node(f, item.id).className, /is-typed/);
  }
  assert.equal(node(f, 'monitoring'), original);
  f.tick(); assert.equal(edge(f, 'parking').attributes['data-relation'], 'включает');
  assert.match(edge(f, 'parking').textContent, /содержит/);
  f.tick(); assert.equal(edge(f, 'monitoring').attributes['data-relation'], 'включает');
  f.tick(); assert.equal(edge(f, 'networks'), originalEdge);
  assert.equal(originalEdge.attributes['data-source'], 'monitoring');
  assert.equal(originalEdge.attributes['data-target'], 'networks');
  assert.equal(originalEdge.attributes['data-relation'], 'контролирует');
  settle(f); assert.ok(edges(f).every(n => n.className.includes('is-checked')));
});

test('complete graph merges all aliases without losing facts and final stage has no document panels', () => {
  const f = fixture(); openStage(f, 2);
  assert.equal(nodes(f).length, 12); assert.equal(edges(f).length, 8);
  assert.equal(edge(f, 'parking').attributes['data-source'], 'jk');
  f.tick();
  assert.equal(node(f, 'jk').style.transform, node(f, 'complex').style.transform);
  assert.equal(node(f, 'object').style.transform, node(f, 'complex').style.transform);
  assert.equal(node(f, 'nets').style.transform, node(f, 'networks').style.transform);
  assert.equal(edge(f, 'parking').attributes['data-source'], 'complex');
  assert.equal(edge(f, 'risks').attributes['data-source'], 'networks');
  f.ids.nextStep.click(); assert.equal(nodes(f).length, 9); assert.equal(edges(f).length, 8);
  assert.equal(f.all().filter(n => n.attributes['data-source-facts']).length, 0);
  assert.equal(f.ids.sourceDocuments, undefined);
  assert.equal(f.all().filter(n => n.attributes['data-qualifier-for'] === 'requirements-year').length, 1);
});

test('RAG shows retrieved passages and missing context; KG-RAG shows an explicit graph-supported answer', () => {
  const f = fixture(); openStage(f, 4);
  const retrieved = f.all().filter(n => n.attributes['data-retrieved-fact']);
  assert.deepEqual(retrieved.map(n => n.attributes['data-retrieved-fact']), ['monitoring', 'risks', 'year']);
  assert.equal(f.all().filter(n => n.attributes['data-missed-fact'] === 'networks').length, 1);
  assert.equal(f.all().filter(n => n.tagName === 'svg' || n.attributes['data-answer-edge']).length, 0);
  assert.match(f.ids.stageWorkspace.textContent, /Не попало в выдачу ретрива в RAG/);
  assert.match(f.ids.stageWorkspace.textContent, /Ответ не подтверждён/);
  assert.match(f.ids.stageWorkspace.textContent, /Кто контролирует эти сети — неизвестно/);
  f.ids.nextStep.click(); assert.doesNotMatch(f.ids.stageWorkspace.textContent, /Ответ: система/);
  f.tick(); f.tick(); f.tick();
  assert.match(f.ids.stageWorkspace.textContent, /Ответ: система мониторинга/);
  assert.equal(f.all().filter(n => n.className === 'chain-link is-found').length, 3);
  assert.equal(f.timers.size, 0);
});

test('training includes path, set and bridge-entity structures and exports supporting facts', async () => {
  const f = fixture(); openStage(f, 6); f.tick(); f.tick();
  assert.equal(edges(f).filter(n=>n.className.includes('is-active')).length,3);
  f.tick();
  assert.equal(nodes(f).filter(n => n.className.includes('is-answer')).length, 3);
  f.tick();
  assert.equal(nodes(f).filter(n => n.className.includes('is-answer')).length, 1);
  f.ids.nextStep.click();
  const choices = f.all().filter(n => n.className === 'training-choice');
  assert.equal(choices.length, 5);
  const expected = [...f.data.paths, ...f.data.structuredExamples];
  choices.forEach((control, index) => {
    control.click();
    assert.equal(control.attributes['aria-pressed'], 'true');
    assert.deepEqual(edges(f).filter(n => n.className.includes('is-active')).map(n => f.data.facts.find(fact => fact.id === n.attributes['data-fact-id']).edge).sort(), [...expected[index].edges].sort());
    assert.deepEqual(nodes(f).filter(n => n.className.includes('is-answer')).map(n => n.attributes['data-node-id']).sort(), [...expected[index].answers || ['networks']].sort());
    assert.match(f.ids.stageWorkspace.textContent, new RegExp(expected[index].answer.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
    assert.equal(f.timers.size, 0);
  });
  assert.equal(f.findButton('Скачать примеры в JSON'),undefined);
  const examples = JSON.parse(JSON.stringify(f.data.dataset())); assert.equal(examples.length, 5);
  for (const item of examples.filter(item => item.kind === 'path')) {
    assert.equal(item.path.length, item.hops);
    for (let i = 1; i < item.path.length; i++) assert.equal(item.path[i-1].object, item.path[i].subject);
  }
  const set = examples.find(item => item.kind === 'set'); assert.equal(set.answers.length, 3); assert.equal(set.evidence.length, 3);
  const conditional = examples.find(item => item.kind === 'conditional');
  assert.equal(conditional.evidence[0].object, conditional.answers[0]); assert.equal(conditional.evidence[1].subject, conditional.answers[0]);
});

test('rapid navigation cancels timers, hidden tabs resume, space does not play and reduced motion settles', () => {
  const f = fixture(); openStage(f, 1); assert.equal(f.timers.size, 1);
  f.ids.nextStep.click(); assert.equal(f.timers.size, 1);
  f.ids.nextStep.click(); assert.equal(f.timers.size, 0);
  openStage(f, 5); f.document.hidden = true; f.document.fire('visibilitychange'); assert.equal(f.timers.size, 0);
  f.document.hidden = false; f.document.fire('visibilitychange'); settle(f);
  f.document.fire('keydown', { key: ' ', target: f.document.body }); assert.equal(f.timers.size, 0);
  f.document.fire('keydown', { key: 'ArrowRight', target: f.document.body }); assert.equal(f.ids.stageTitle.textContent, f.data.steps[4].title);
  const r = fixture({ setup(context) { context.window.matchMedia = () => ({ matches: true }); } });
  assert.equal(r.timers.size, 0); assert.equal(edges(r).filter(n => n.attributes['aria-hidden'] === 'false').length, 8);
  openStage(r, 1); assert.ok(nodes(r).every(n => n.attributes['data-type']));
  openStage(r, 5); assert.match(r.ids.stageWorkspace.textContent, /Ответ: система мониторинга/); assert.equal(r.timers.size, 0);
});


test('third training frame shows dataset composition and all ablations, and returns to examples', () => {
  const f = fixture(); openStage(f, 8); settle(f);
  const text = f.ids.stageWorkspace.textContent;
  for (const value of ['Состав датасета', '428 238', '43 333', 'HotpotQA', 'TAT-QA', 'MuSiQue', 'ConFiQA', '57.5', '73.9', '34.8', '71.7']) {
    assert.ok(text.includes(value), value);
  }
  assert.equal(f.all().filter(n => n.className === 'occ-bar-row').length, 12);
  assert.equal(nodes(f).length, 0);
  assert.doesNotMatch(text, /Прирост указан|Источник: статья OCC-RAG|Последовательно добавляем/);
  f.ids.previousStep.click(); assert.equal(f.ids.stageTitle.textContent, f.data.steps[7].title);
  assert.equal(nodes(f).length, 9);
  f.ids.nextStep.click(); f.ids.nextStep.click();
  assert.equal(f.ids.stageTitle.textContent, f.data.steps[6].title);
});
