const {test}=require('node:test');
const assert=require('node:assert/strict');
const {fixture}=require('./helpers/dom');
function setup(){
 return fixture({page:'ontology.html',scripts:['js/graph.js'],setup(context){
  context.window.DemoTypography={format:String};
  class DataSet {constructor(items){this.items=new Map(items.map((item,i)=>[item.id??'edge:'+i,{...item,id:item.id??'edge:'+i}]));}forEach(fn){this.items.forEach(fn);}get(id){return this.items.get(id);}update(patch){this.items.set(patch.id,{...this.items.get(patch.id),...patch});}}
  class Network {constructor(_host,_data,options){this.options=options;this.events={};}on(name,fn){this.events[name]=fn;}once(name,fn){this.events[name]=fn;}setOptions(options){this.changed=options;}destroy(){} }
  context.vis={DataSet,Network};
 }});
}
test('AutoOntic and Wikontic use identical entity rendering, sizing and typography',()=>{
 const f=setup(), kit=f.context.window.GraphKit;
 const wiki=kit.buildElements([{id:'f',subject:'Alpha',relation:'rel',object:'Beta',qualifiers:[]}],{highlightEntities:['Alpha']});
 const auto=kit.buildElements([{id:'f',subject:'a',relation:'rel',object:'b',qualifiers:[]}],{entityInfo:new Map([['a',{label:'Alpha',type:'Person'}],['b',{label:'Beta',type:'Company'}]]),highlightEntities:['a']});
 for(let i=0;i<2;i++)for(const field of ['label','shape','color','size','font','borderWidth'])assert.deepEqual(auto.nodes[i][field],wiki.nodes[i][field]);
 assert.equal(auto.edges[0].label,wiki.edges[0].label);
});
test('custom labels preserve distinct IDs, isolated entities and qualifier diamonds',()=>{
 const f=setup(), kit=f.context.window.GraphKit;
 const result=kit.buildElements([{id:'fact',subject:'a',relation:'rel',object:'b',qualifiers:[{relation:'date',object:'2024'}]}],{entityInfo:new Map([['a',{label:'Same',type:'Person'}],['b',{label:'Same',type:'Place'}],['isolated',{label:'Alone',type:'Thing'}]])});
 assert.equal(result.nodes.filter(n=>!n.__isStatement).length,4);
 assert.equal(result.nodes.find(n=>n.id==='isolated').label,'Alone');
 assert.equal(result.nodes.find(n=>n.id==='st:fact').shape,'diamond');
 assert.match(result.nodes.find(n=>n.id==='st:fact').title,/Same/);
 assert.equal(result.nodes.find(n=>n.id==='2024').shape,'dot');
 assert.equal(result.nodes.find(n=>n.id==='st:fact').label,'rel');
 assert.deepEqual(Array.from(result.edges, e=>[e.from,e.to,e.label,e.arrows,Boolean(e.dashes)]),[
  ['a','b','rel','to',false],
  ['a','st:fact',undefined,undefined,true],
  ['b','st:fact',undefined,undefined,true],
  ['st:fact','2024','date','to',true],
 ]);
 assert.ok(result.edges.every(e=>e.__factId==='fact'));
});
test('shared network keeps Wikontic interaction options and passes original fact IDs to edge inspection',()=>{
 const f=setup();let chosen;
 const handle=f.context.window.GraphKit.renderNetwork(f.ids.entityNetwork,[{id:'source-fact',subject:'A',relation:'rel',object:'B',qualifiers:[]}],{onEdgeClick:id=>chosen=id});
 assert.equal(handle.network.options.physics.solver,'forceAtlas2Based');
 assert.equal(handle.network.options.interaction.zoomView,true);
 handle.network.events.click({nodes:[],edges:['edge:0']});
 assert.equal(chosen,'source-fact');
});

test('normal graphs keep repulsion active after stabilization; reduced motion freezes only the settled layout',()=>{
 const f=setup(), facts=[{id:'f',subject:'A',relation:'rel',object:'B',qualifiers:[]}];
 const h=f.context.window.GraphKit.renderNetwork(f.ids.entityNetwork,facts);
 assert.equal(h.network.options.physics.enabled,true);
 assert.equal(h.network.events.stabilizationIterationsDone,undefined);
 assert.equal(f.timers.size,0);
 f.context.window.matchMedia=()=>({matches:true});
 const r=f.context.window.GraphKit.renderNetwork(f.ids.entityNetwork,facts);
 assert.equal(r.network.changed,undefined);
 r.network.events.stabilizationIterationsDone();
 assert.equal(r.network.changed.physics,false);
});
