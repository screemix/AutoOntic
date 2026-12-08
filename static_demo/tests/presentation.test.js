const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const vm = require('node:vm');
function fixture() {
  class Element {
    constructor() { this.children=[]; this.dataset={}; this.style={setProperty:(k,v)=>this.style[k]=v}; this.events={}; this.classList={add(){},remove(){}}; }
    appendChild(child) { if(child.parentElement) child.parentElement.children=child.parentElement.children.filter(x=>x!==child); this.children.push(child); child.parentElement=this; return child; }
    before(marker) { const parent=this.parentElement; parent.children.splice(parent.children.indexOf(this),0,marker); marker.parentElement=parent; }
    replaceWith(node) { const parent=this.parentElement; if(node.parentElement) node.parentElement.children=node.parentElement.children.filter(x=>x!==node); parent.children[parent.children.indexOf(this)]=node; node.parentElement=parent; }
    addEventListener(key,fn) { this.events[key]=fn; }
    setAttribute() {}
    focus() { this.focused=true; }
    showModal() { this.open=true; }
    close() { this.open=false; this.events.close(); }
    closest() { return this.parentElement===dialog ? dialog : null; }
  }
  const body=new Element(), panel=new Element(), area=new Element(), board=new Element(), root=new Element();
  area.clientWidth=900; area.clientHeight=330; area.appendChild(board); body.appendChild(panel);
  let dialog; const media={matches:true};
  const document={body,documentElement:root,createComment:()=>new Element(),createElement:tag=>{const n=new Element();if(tag==='dialog')dialog=n;return n;},
    querySelector:()=>({offsetHeight:58}),querySelectorAll:selector=>selector==='.auto-board'?[board]:selector==='.auto-scroll'?[area]:[panel]};
  const listeners={};const window={matchMedia:()=>media,addEventListener:(name,fn)=>listeners[name]=fn,dispatchEvent:event=>{if(listeners[event.type])listeners[event.type]();}};
  vm.runInNewContext(readFileSync(require.resolve('../js/presentation.js'),'utf8'),{window,document,requestAnimationFrame:fn=>fn(),ResizeObserver:class{observe(){}},Event:class{constructor(type){this.type=type;}}});
  return {panel,area,board,root,body,dialog,media,listeners};
}
test('board fits available height and restores natural mobile sizing on resize',()=>{
  const f=fixture(); assert.equal(f.board.style.transform,'scale(0.5)');assert.equal(f.board.style.left,'150px');
  assert.equal(f.root.style['--demo-header'],'58px');
  f.media.matches=false;f.listeners.resize();assert.equal(f.board.style.transform,'');assert.equal(f.board.style.left,'');
});
test('expand and close preserve the live diagram and restore keyboard focus',()=>{
  const f=fixture(),button=f.panel.children[0];button.events.click();
  assert.equal(f.dialog.open,true);assert.equal(f.panel.parentElement,f.dialog);
  f.dialog.children[0].events.click();
  assert.equal(f.dialog.open,false);assert.equal(f.panel.parentElement,f.body);assert.equal(button.focused,true);
});
