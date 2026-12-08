const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const vm = require('node:vm');
const root = resolve(__dirname, '..');
const pages = ['index.html', 'walkthrough.html', 'person.html', 'autoontic.html', 'ontology.html'];
const keys = ['intro', 'wikontic', 'dossiers', 'personal', 'auto-method', 'autoontik'];
function setup(pathname, hash = '') {
  const html = readFileSync(resolve(root, 'index.html'), 'utf8');
  const links = [...html.matchAll(/<a href="([^"]+)" data-nav="([^"]+)">/g)].map(([, href, key]) => ({
    attributes: { href, 'data-nav': key }, listeners: {},
    getAttribute(name) { return this.attributes[name]; }, setAttribute(name, value) { this.attributes[name] = value; },
    removeAttribute(name) { delete this.attributes[name]; }, addEventListener(name, fn) { this.listeners[name] = fn; },
  }));
  const listeners = {}, location = { pathname, hash };
  const window = { location, addEventListener(name, fn) { listeners[name] = fn; } };
  const document = { readyState: 'complete', querySelectorAll() { return links; }, querySelector() { return null; } };
  vm.runInNewContext(readFileSync(resolve(root, 'js/navigation.js'), 'utf8'), { window, document });
  return { links, location, window, listeners, active: () => links.filter((link) => link.attributes['aria-current'] === 'page').map((link) => link.attributes['data-nav']) };
}
test('every page has identical navigation, order and shared stylesheet/script', () => {
  const headers = pages.map((page) => readFileSync(resolve(root, page), 'utf8').match(/<header class="topbar global-topbar">[\s\S]*?<\/header>/)[0]);
  headers.forEach((header) => assert.equal(header, headers[0]));
  assert.deepEqual([...headers[0].matchAll(/data-nav="([^"]+)"/g)].map((match) => match[1]), keys);
  pages.forEach((page) => { const html = readFileSync(resolve(root, page), 'utf8'); assert.ok(html.includes('css/navigation.css')); assert.ok(html.includes('js/navigation.js')); });
});
test('correct active item on every page and direct main-section URL', () => {
  for (const [path, hash, expected] of [['/', '', 'intro'], ['/index.html', '#dossiers', 'dossiers'], ['/index.html', '#autoontik', 'autoontik'], ['/walkthrough.html', '', 'wikontic'], ['/person.html', '', 'personal'], ['/autoontic.html', '', 'auto-method'], ['/ontology.html', '', 'autoontik']]) {
    assert.deepEqual(setup(path, hash).active(), [expected]);
  }
});
test('same-page links preserve the root document; browser history updates active state', () => {
  const f = setup('/'); let prevented = false;
  f.links[2].listeners.click({ button: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true); assert.equal(f.location.pathname, '/'); assert.equal(f.location.hash, 'dossiers');
  f.location.hash = '#dossiers'; f.listeners.hashchange(); assert.deepEqual(f.active(), ['dossiers']);
  f.location.hash = '#intro'; f.listeners.hashchange(); assert.deepEqual(f.active(), ['intro']);
});
test('cross-page and modified clicks keep native link behavior', () => {
  const f = setup('/person.html');
  f.links[2].listeners.click({ button: 0, preventDefault() { assert.fail('Cross-page navigation intercepted'); } });
  const main = setup('/');
  main.links[2].listeners.click({ button: 0, ctrlKey: true, preventDefault() { assert.fail('Modified click intercepted'); } });
});
