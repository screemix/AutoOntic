const {test}=require('node:test');
const assert=require('node:assert/strict');
const {fixture}=require('./helpers/dom');
const setup=options=>fixture({page:'autoontic.html',scripts:['js/autoontic-data.js','js/autoontic.js'],globalName:'AutoOnticDemo',...options});
function open(f,index){while(!f.ids.autoPrevious.disabled)f.ids.autoPrevious.click();for(let i=0;i<index;i++)f.ids.autoNext.click();}
function finish(f){let n=0;while(f.timers.size&&n++<20)f.tick();assert.equal(f.timers.size,0);}

test('seven original scenes retain source identity and the complete substage timeline',()=>{
 const f=setup();assert.equal(f.data.scenes.length,7);assert.match(f.data.source,/AutoOnto\/demo_animation/);assert.match(f.data.sourceSha256,/^[a-f0-9]{64}$/);
 assert.equal(f.data.scenes.reduce((n,s)=>n+s.phases.length,0),46);
 f.data.scenes.forEach((scene,i)=>{assert.equal(scene.sourceId,'scene-'+(i+1));assert.match(scene.markup,new RegExp('id="scene-'+(i+1)+'"'));scene.phases.forEach((phase,j)=>{assert.equal(typeof phase.text,'string');if(j)assert.ok(phase.at>scene.phases[j-1].at);});});
});
test('every substage plays once on entry, holds its result and never changes scenes automatically',()=>{
 const f=setup();for(let scene=0;scene<7;scene++){
  const item=f.data.scenes[scene];assert.equal(f.ids.autoTitle.textContent,item.title);assert.equal(f.ids.autoBoard.attributes['data-substage'],'0');
  for(let phase=1;phase<item.phases.length;phase++){f.tick();assert.equal(f.ids.autoBoard.attributes['data-substage'],String(phase));}
  assert.equal(f.timers.size,0);assert.equal(f.ids.autoTitle.textContent,item.title);if(scene<6)f.ids.autoNext.click();
 }
 assert.match(f.ids.autoNext.attributes['aria-label'],/заново/);f.ids.autoNext.click();assert.equal(f.ids.autoTitle.textContent,f.data.scenes[0].title);
});
test('relation scene retains original clusters, verification, merge and explicit no-merge decision',()=>{
 const s=setup().data.scenes[1];
 for(const text of ['Contriever','HDBSCAN','LLM подтверждает синонимичность','Отдельный кластер','не относится к этому отношению.','Объединить','starred in','was directed by','helmed','каноническое отношение'])assert.ok(s.markup.includes(text),text);
 assert.match(s.markup,/cluster-boundary/);assert.match(s.markup,/ellipse/);assert.match(s.markup,/drift vanish/);
});
test('type scene keeps synonym approval, the hyponymy question, split and an explicit is-a result',()=>{
 const s=setup().data.scenes[2];for(const text of ['movie','documentary film','Синонимы','Каждый film','Нет.','Разделить','split-result'])assert.ok(s.markup.includes(text),text);
 const steps=s.phases.map(p=>p.text);assert.match(steps[2],/синонимы/);assert.match(steps[4],/Нет/);assert.match(steps[5],/Разделить/);
});
test('hierarchy ports candidate route, parent/child checks, threshold decision and consolidation',()=>{
 const s=setup().data.scenes[3];for(const text of ['Кандидат: war film','route-dot','--x0','--x1','--x2','--x3','Проверка родителя','Проверка на дочерние типы','B=4','Консолидировать','film style','синтезирован','courtroom drama'])assert.ok(s.markup.includes(text),text);
 assert.match(s.markup,/thread-draw is-a retract/);assert.match(s.phases[4].text,/B=4/);
});
test('entity scene preserves compatible branches, merging and blocked comparisons',()=>{
 const s=setup().data.scenes[4];for(const text of ['zone-person','zone-film','zone-org','Christopher','Chris','C.','Nolan','Universal Pictures','[Person]','[Film]','[Organization]','J. Robert Oppenheimer','Oppenheimer','Разные ветви','не сравниваем разные типы','cut-x'])assert.ok(s.markup.includes(text),text);
 assert.match(s.phases.at(-1).text,/Не объединяем/);
 assert.doesNotMatch(s.markup,/Paris|Место — ветвь|ветвь [ABC]/);
 for(const label of ['Ветвь иерархии Человек','Ветвь иерархии Фильм','Ветвь иерархии Организация']) assert.ok(s.markup.includes(label));
 assert.match(s.phases.at(-1).text,/Oppenheimer \[Film\].*J\. Robert Oppenheimer \[Person\]/);
});
test('direction alignment shows inverse normalization without constraint strength',()=>{
 const f=setup(),s=f.data.scenes[5];
 for(const text of ['Direct form','Inverse form','was directed by','directed →','direction-entity','Одно отношение, одно направление'])assert.ok(s.markup.includes(text),text);
 for(const text of ['hard','meter','92%','constraint strength'])assert.ok(!s.markup.includes(text),text);
 assert.equal(s.outcome,'');assert.match(f.data.scenes[6].markup,/data-qualifier-for="film"/);
});
test('arrow-only controls, visibility handling, rapid navigation and reduced motion remain intact',()=>{
 const f=setup();f.ids.autoNext.click();f.ids.autoNext.click();assert.equal(f.timers.size,1);
 f.document.hidden=true;f.document.fire('visibilitychange');assert.equal(f.timers.size,0);
 f.document.hidden=false;f.document.fire('visibilitychange');finish(f);const title=f.ids.autoTitle.textContent;
 f.document.fire('keydown',{key:' ',target:f.document.body});assert.equal(f.ids.autoTitle.textContent,title);assert.equal(f.timers.size,0);
 f.document.fire('keydown',{key:'ArrowRight',target:f.document.body});assert.equal(f.ids.autoTitle.textContent,f.data.scenes[3].title);
 for(const id of ['autoPlay','autoRestart','autoSpeed','autoTimeline','autoScenes','autoPhase','autoOutcome'])assert.equal(f.ids[id],undefined);
 const r=setup({setup(context){context.window.matchMedia=()=>({matches:true});}});open(r,5);assert.equal(r.timers.size,0);assert.equal(r.ids.autoBoard.attributes['data-substage'],String(r.data.scenes[5].phases.length-1));
});


test('extraction shows four source-supported triplets in order, each connected to the input',()=>{
 const scene=setup().data.scenes[0];
 assert.equal((scene.markup.match(/data-triplet=/g)||[]).length,4);
 assert.equal((scene.markup.match(/class="thread-draw extraction-wire"/g)||[]).length,4);
 assert.match(scene.markup,/Извлечённые триплеты/);
 assert.doesNotMatch(scene.markup,/<b[ >]/);
 for(const phrase of ['directed','premiered in','about','distributed']) {
  assert.ok(scene.markup.includes(phrase));
  assert.ok(scene.phases.some(phase=>phase.text.includes(phrase)));
 }
 const f=setup();
 for(let i=1;i<=4;i++) { f.tick();assert.equal(f.ids.autoBoard.attributes['data-substage'],String(i)); }
 finish(f);assert.equal(f.ids.autoTitle.textContent,scene.title);
});

test('source is shown first and arrows reveal in sync with their triplets',()=>{
 const scene=setup().data.scenes[0];
 const wires=[...scene.markup.matchAll(/<path class="thread-draw extraction-wire"[^>]*--d:([\d.]+)s/g)].map(m=>Number(m[1]));
 const rows=[...scene.markup.matchAll(/<div class="extraction-row"[^>]*--d:([\d.]+)s/g)].map(m=>Number(m[1]));
 assert.deepEqual(wires,rows);assert.equal(rows.length,4);assert.ok(rows[0]>=2);
 for(let i=0;i<rows.length;i++) { assert.equal(scene.phases[i+1].at,rows[i]*1000);if(i)assert.ok(rows[i]-rows[i-1]>=1.5); }
});
