const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const vm = require('node:vm');
const root = resolve(__dirname, '../..');

class Element {
  constructor(tag) {
    this.tagName = tag; this.children = []; this.attributes = {}; this.listeners = {};
    this.style = {}; this._text = ''; this.value = ''; this.className = ''; this.scrollLeft = 0;
    this.classList = {
      add: (name) => { this.className += ' ' + name; },
      toggle: (name, on) => {
        const classes = new Set(this.className.split(' ').filter(Boolean));
        if (on) classes.add(name); else classes.delete(name);
        this.className = [...classes].join(' ');
      },
    };
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(''); }
  append(...nodes) { nodes.forEach((node) => this.appendChild(node)); }
  appendChild(node) { node.parent = this; this.children.push(node); return node; }
  replaceChildren(...nodes) { this.children = []; this._text = ''; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); if (name === 'class') this.className = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  after(node) { node.parent = this.parent; this.parent.children.splice(this.parent.children.indexOf(this) + 1, 0, node); }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(name, action) { (this.listeners[name] ||= []).push(action); }
  fire(name, extra = {}) {
    const event = { target: this, preventDefault() { this.defaultPrevented = true; }, stopPropagation() {}, ...extra };
    for (const action of this.listeners[name] || []) action(event);
  }
  click() { if (!this.disabled) this.fire('click'); }
  focus() { this.focused = true; }
  remove() { this.parent.children = this.parent.children.filter((child) => child !== this); }
  closest() { return ['input', 'button', 'select', 'textarea', 'a'].includes(this.tagName) || this.attributes.role === 'button' ? this : null; }
}
function descendants(node) { return [node, ...node.children.flatMap(descendants)]; }
function fixture(options = {}) {
  const page = options.page || 'walkthrough.html';
  const scripts = options.scripts || ['js/walkthrough-data.js', 'js/walkthrough.js'];
  const body = new Element('body'); const ids = {};
  const html = readFileSync(resolve(root, page), 'utf8');
  for (const [, tag, id] of html.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"/g)) {
    ids[id] = body.appendChild(new Element(tag));
  }
  const layout = body.appendChild(new Element('div')); layout.className = 'walkthrough-layout';
  if (ids.demoSpeed) ids.demoSpeed.value = '6500';
  if (ids.autoSpeed) ids.autoSpeed.value = '2200';
  const document = new Element('document'); document.body = body;
  document.createElement = (tag) => new Element(tag);
  document.createElementNS = (_, tag) => new Element(tag);
  document.createTextNode = (text) => { const node = new Element('#text'); node.textContent = text; return node; };
  document.getElementById = (id) => ids[id] || descendants(body).find((node) => node.id === id);
  document.querySelector = (selector) => descendants(body).find((node) => selector.startsWith('.') ? node.className.split(' ').includes(selector.slice(1)) : node.attributes['data-node-id'] === selector.match(/"([^"]+)"/)[1]);
  const timers = new Map(); let nextTimer = 0; let exported;
  const context = vm.createContext({ window: {}, document, Blob,
    URL: { createObjectURL(blob) { exported = blob; return 'blob:demo'; }, revokeObjectURL() {} },
    setTimeout(fn) { timers.set(++nextTimer, fn); return nextTimer; }, clearTimeout(id) { timers.delete(id); },
  });
  context.requestAnimationFrame = (fn) => fn();
  if (options.setup) options.setup(context, { ids, document });
  for (const file of scripts) vm.runInContext(readFileSync(resolve(root, file), 'utf8'), context, { filename: file });
  const all = () => descendants(body);
  const findButton = (label) => all().find((node) => node.tagName === 'button' && node.textContent === label);
  const step = (index) => { const timeline = ids.demoTimeline || ids.autoTimeline; timeline.value = String(index); timeline.fire('input'); };
  return { context, ids, document, data: context.window[options.globalName || 'WalkthroughData'], all, findButton, step,
    tick() { const [id, fn] = timers.entries().next().value; timers.delete(id); fn(); },
    timers, exported: () => exported };
}

module.exports = { fixture, descendants };
