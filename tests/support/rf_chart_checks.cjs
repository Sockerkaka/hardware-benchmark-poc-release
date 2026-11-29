// Behavioral unit tests of the bundled script using a minimal, in-memory DOM double.
// This does not launch or automate a browser and does not prove visual/accessibility quality.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const documentText = fs.readFileSync(process.argv[2], 'utf8');
const data = JSON.parse(documentText.match(/<script id="report-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const script = documentText.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor(tag='div') {this.tag=tag;this.children=[];this.attributes={};this.events={};this.textContent='';this.value='';this.checked=false;this.disabled=false;this.hidden=false;this.dataset={};}
  setAttribute(key,value){this.attributes[key]=String(value);}
  appendChild(child){this.children.push(child);return child;}
  replaceChildren(){this.children=[];}
  addEventListener(event,callback){this.events[event]=callback;}
  set selectedIndex(value){if(value===0)this.value='1';}
}
const nodes=Object.fromEntries(['report-data','metric','statistic','group','samples','chart','chart-caption','metric-hint','accuracy-key','reset','interactive'].map(id=>[id,new Element()]));
nodes['report-data'].textContent=JSON.stringify(data);
nodes.metric.value='training';nodes.statistic.value='median';nodes.group.value='1';
const checks=data.cases.map(row=>{const e=new Element('input');e.dataset.case=row.case_id;e.checked=row.status==='ok';e.disabled=!e.checked;return e;});
const doc={getElementById:id=>nodes[id],querySelectorAll:()=>checks,createElementNS:(_,tag)=>new Element(tag)};
vm.runInNewContext(script,{document:doc},{timeout:1000});
const bars=()=>nodes.chart.children.filter(n=>n.tag==='rect');
const circles=()=>nodes.chart.children.filter(n=>n.tag==='circle');
const text=()=>nodes.chart.children.map(n=>n.textContent).join(' ');
const change=()=>nodes.metric.events.change();
assert.equal(bars().length,3);
assert.equal(nodes.statistic.disabled,true);
assert.match(text(),/ms/);
// Independent expected geometry: normalized fit time in milliseconds, linear zero origin.
const fits=data.cases.map(r=>r.stages.training.mean_seconds*1000);
bars().forEach((bar,i)=>assert.ok(Math.abs(Number(bar.attributes.width)-620*fits[i]/(Math.max(...fits)*1.16))<1e-8));
nodes.metric.value='prediction';nodes.samples.checked=true;change();
assert.equal(nodes.statistic.disabled,false);assert.equal(circles().length,15);
assert.match(nodes['chart-caption'].textContent,/median of five calls/);
nodes.statistic.value='mean';nodes.statistic.events.change();
assert.match(nodes['chart-caption'].textContent,/mean of five calls/);
const predictionMax=Math.max(...data.cases.flatMap(r=>r.stages.prediction.samples_seconds))*1000*1.16;
bars().forEach((bar,i)=>assert.ok(Math.abs(Number(bar.attributes.width)-620*data.cases[i].stages.prediction.mean_seconds*1000/predictionMax)<1e-8));
checks[0].checked=false;checks[0].events.change();assert.equal(bars().length,2);assert.equal(circles().length,10);
checks.forEach(c=>c.checked=false);change();assert.equal(bars().length,0);assert.match(text(),/No valid cases/);
nodes.reset.events.click();assert.equal(bars().length,3);assert.equal(nodes.metric.value,'training');assert.equal(nodes.samples.checked,false);
nodes.metric.value='accuracy';change();assert.equal(bars().length,6);assert.equal(nodes['accuracy-key'].hidden,false);
assert.equal(nodes.samples.disabled,true);
data.cases.forEach((row,i)=>{
  assert.ok(Math.abs(Number(bars()[i*2].attributes.width)-620*row.quality.accuracy)<1e-8);
  assert.ok(Math.abs(Number(bars()[i*2+1].attributes.width)-620*row.quality.baseline_accuracy)<1e-8);
});
assert.match(text(),/100 %/);
nodes.group.value='unknown';nodes.group.events.change();assert.equal(bars().length,0);
assert.match(nodes['chart-caption'].textContent,/Choose a valid group/);
console.log('Chart behavior passed: units, geometry, fit/prediction/accuracy, mean/median, samples, filtering, empty state, reset, group separation. In-memory DOM only.');
