// Pure DOM-double interaction tests, not a browser or accessibility certification.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor() {this.dataset={};this.style={};this.events={};this.checked=false;this.hidden=false;this.value='';this.textContent='';}
  addEventListener(name, callback) {this.events[name]=callback;}
  set selectedIndex(index) {assert.equal(index,0);this.value='group-a';}
}
const group = new Element(); group.value='group-a';
const samples = new Element();
const reset = new Element();
const selection = new Element();
const sizes = ['1024','4096'].map(value=>{const e=new Element();e.value=value;e.checked=true;return e;});
const charts = ['group-a','group-b'].map(id=>{const e=new Element();e.dataset.chartGroup=id;return e;});
const points = ['1024','4096'].map(size=>{const e=new Element();e.dataset.plotSize=size;return e;});
const calls = [new Element(),new Element()];
const selectors = {'#group':group,'#samples':samples,'#reset':reset,'#selection':selection};
const all = {'input[data-size-control]':sizes,'[data-chart-group]':charts,'[data-plot-size]':points,'.sample':calls};
const doc = {
  querySelector: selector=>{assert.ok(selector in selectors);return selectors[selector];},
  querySelectorAll: selector=>{assert.ok(selector in all,'Only chart controls/marks may be changed, never trial tables');return all[selector];}
};
vm.runInNewContext(script,{document:doc},{timeout:1000});
assert.equal(charts[0].hidden,false); assert.equal(charts[1].hidden,true);
assert.equal(calls[0].style.display,'none');
sizes[0].checked=false; sizes[0].events.change();
assert.equal(points[0].style.display,'none'); assert.equal(points[1].style.display,'');
samples.checked=true;samples.events.change();assert.equal(calls[0].style.display,'');
group.value='group-b';group.events.change();assert.equal(charts[0].hidden,true);
sizes[1].checked=false;sizes[1].events.change();assert.match(selection.textContent,/no training rows/);
reset.events.click();assert.equal(group.value,'group-a');assert.ok(sizes.every(e=>e.checked));
assert.equal(samples.checked,false);assert.equal(charts[0].hidden,false);
console.log('PASS: group/size filtering, sample toggle, empty selection, reset, and no table mutation.');
