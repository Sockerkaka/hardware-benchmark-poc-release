"""Bundled, network-free styles and progressive enhancement for RF reports."""

CSS = r"""
:root{color-scheme:light;--ink:#183047;--muted:#4b6074;--line:#d7e1e8;--paper:#fff;
--blue:#2164c0;--teal:#087e85;--purple:#8054bd;--amber:#965800}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:auto;padding:40px 24px 56px}header{margin-bottom:28px}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:var(--teal)}
h1{font-size:clamp(30px,5vw,46px);line-height:1.12;letter-spacing:-.035em;margin:12px 0}
h2{font-size:23px;letter-spacing:-.025em;margin:0 0 12px}h3{font-size:17px;margin:14px 0 8px}
p{margin:8px 0 16px}.lede{font-size:19px;max-width:780px;color:var(--muted)}
.meta,.muted,small{color:var(--muted)}.meta{overflow-wrap:anywhere;font-size:14px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}
.card,.panel{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:22px}
.card strong{display:block;font-size:28px;letter-spacing:-.03em}.card span{font-size:14px;color:var(--muted)}
.panel{margin:18px 0;box-shadow:0 4px 16px #17304a04}.intro{max-width:880px}
.controls{display:flex;gap:18px;flex-wrap:wrap;padding:16px 0;border-bottom:1px solid var(--line)}
label{font-size:14px;font-weight:650}select,button{font:inherit;border:1px solid #aabac7;border-radius:8px;
padding:9px 12px;color:var(--ink);background:white}label select{display:block;margin-top:6px}
button{cursor:pointer}button:hover{background:#eef4fa}button:disabled{cursor:default;opacity:.55}
fieldset{border:0;padding:12px 0 0;margin:0}legend{font-size:14px;font-weight:650;padding-top:12px}
.case-controls{display:flex;gap:16px;flex-wrap:wrap}input{accent-color:var(--blue);width:17px;height:17px;
vertical-align:middle;margin:0 7px 0 0}.case-controls label{padding:5px 0}
:focus-visible{outline:3px solid #de8100;outline-offset:3px}
#chart{width:100%;min-width:640px;height:auto;min-height:100px;display:block;margin:14px 0 4px}
.chart-wrap{overflow-x:auto}svg text{font-family:system-ui,sans-serif;fill:var(--ink)}
.key{display:flex;gap:22px;flex-wrap:wrap;font-size:14px}.dot{display:inline-block;width:11px;height:11px;
border-radius:50%;background:var(--blue);margin-right:7px}.baseline{background:#8495a5}
.note{background:#eef5fb;border-left:3px solid var(--blue);padding:12px 16px;border-radius:0 8px 8px 0}
.warning{background:#fff7e7;border-left:3px solid var(--amber);padding:12px 16px;border-radius:0 8px 8px 0}
.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;
font-size:14px}caption{text-align:left;color:var(--muted);padding:0 0 12px}th,td{text-align:left;
padding:12px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:12px;
letter-spacing:.035em;text-transform:uppercase;background:#f4f7fa}.status{font-weight:650}
details{border-top:1px solid var(--line);padding:14px 0}summary{cursor:pointer;font-weight:650}
details p{max-width:850px;margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f4f7fa;padding:14px;border-radius:8px;font-size:12px;max-height:430px;overflow:auto}
.badge{font-size:12px;background:#e8f1f5;border-radius:20px;padding:4px 10px;display:inline-block}
footer{font-size:13px;color:var(--muted);padding:8px 0}noscript{display:block;padding:12px}
[hidden]{display:none!important}@media(max-width:600px){main{padding:24px 14px}.cards{gap:8px}
.card{padding:14px}.card strong{font-size:23px}.panel{padding:16px}.controls{gap:12px}}
@media print{body{background:white}main{max-width:none;padding:0}.controls,fieldset,button{display:none}
.panel{box-shadow:none;break-inside:avoid}details pre{max-height:none}.table-wrap{overflow:visible}}
"""

SCRIPT = r"""
'use strict';
(() => {
  const data = JSON.parse(document.getElementById('report-data').textContent);
  const metric = document.getElementById('metric');
  const statistic = document.getElementById('statistic');
  const group = document.getElementById('group');
  const samples = document.getElementById('samples');
  const chart = document.getElementById('chart');
  const caption = document.getElementById('chart-caption');
  const hint = document.getElementById('metric-hint');
  const checks = [...document.querySelectorAll('[data-case]')];
  const colors = ['#2164c0','#087e85','#8054bd'];
  const ns = 'http://www.w3.org/2000/svg';
  function element(tag, attributes, label) {
    const node = document.createElementNS(ns, tag);
    for (const [key,value] of Object.entries(attributes)) node.setAttribute(key,String(value));
    if (label !== undefined) node.textContent = label;
    return node;
  }
  function add(tag,attributes,label) {
    const node = element(tag,attributes,label); chart.appendChild(node); return node;
  }
  function draw() {
    const mode = metric.value, stat = statistic.value;
    const selected = new Set(checks.filter(c=>c.checked).map(c=>c.dataset.case));
    const rows = data.cases.filter(r=>r.status==='ok' && String(r.group)===group.value && selected.has(r.case_id));
    statistic.disabled = mode !== 'prediction'; samples.disabled = mode !== 'prediction';
    document.getElementById('accuracy-key').hidden = mode !== 'accuracy';
    hint.textContent = mode === 'training'
      ? 'Training: time to build a new forest. Each bar is ONE fit, not an average of repeated fits. Lower means less time for this workload.'
      : mode === 'prediction'
      ? 'Prediction: one call classifies all 2,048 held-out examples. Five calls reuse the same fitted forest; the warmup is excluded. Dots show individual calls, not independent training trials.'
      : 'Accuracy: the share of held-out examples classified correctly. The grey bar always predicts the majority class from the training data. Higher accuracy here does not establish real-world quality.';
    chart.replaceChildren();
    const unit = mode==='accuracy' ? '%' : 'ms';
    const label = mode==='training' ? 'Training time' : mode==='prediction' ? 'Prediction batch latency' : 'Held-out accuracy';
    const title = add('title',{},label+' — '+unit);
    title.id='svg-title';
    add('desc',{},'Horizontal bars start at zero. Exact values and every case, including failures, are in the results table below.');
    if (!rows.length) {
      chart.setAttribute('viewBox','0 0 920 110');
      add('text',{x:20,y:50,'font-size':17},'No valid cases selected in this group.');
      caption.textContent='Choose a valid group and at least one training size. All outcomes remain in the table.';
      return;
    }
    const value = row => mode==='accuracy' ? row.quality.accuracy*100
      : row.stages[mode][mode==='training' ? 'mean_seconds' : stat+'_seconds']*1000;
    const maximum = mode==='accuracy' ? 100 : Math.max(...rows.flatMap(row=>
      mode==='prediction' && samples.checked ? row.stages.prediction.samples_seconds.map(x=>x*1000) : [value(row)]))*1.16;
    const upper = maximum > 0 ? maximum : 1;
    const left=155,width=620,height=65+rows.length*90;
    chart.setAttribute('viewBox',`0 0 920 ${height}`);
    for(let i=0;i<=4;i++) {
      const x=left+width*i/4;
      add('line',{x1:x,y1:25,x2:x,y2:height-35,stroke:'#dce5ec'});
      add('text',{x,y:height-12,'text-anchor':'middle','font-size':12},
        (upper*i/4).toLocaleString('en-US',{maximumFractionDigits:3})+' '+unit);
    }
    rows.forEach((row,index)=>{
      const y=35+index*90, measured=value(row);
      add('text',{x:left-15,y:y+20,'text-anchor':'end','font-size':14},row.case_id.slice(6)+' rows');
      const bar=add('rect',{x:left,y,width:width*measured/upper,height:28,rx:4,
        fill:colors[data.cases.indexOf(row)%3]});
      bar.appendChild(element('title',{},`${row.case_id}: ${measured.toFixed(6)} ${unit}`));
      add('text',{x:left+width*measured/upper+9,y:y+20,'font-size':14,'font-weight':650},
        measured.toLocaleString('en-US',{maximumFractionDigits:3})+' '+unit);
      if(mode==='accuracy') {
        const baseline=row.quality.baseline_accuracy*100;
        add('rect',{x:left,y:y+35,width:width*baseline/100,height:12,rx:3,fill:'#8495a5'});
        add('text',{x:left+width*baseline/100+9,y:y+46,'font-size':12},baseline.toFixed(2)+'% baseline');
      }
      if(mode==='prediction' && samples.checked) {
        row.stages.prediction.samples_seconds.forEach((sample,i)=>{
          const dot=add('circle',{cx:left+width*sample*1000/upper,cy:y+40+(i%2)*7,r:4,
            fill:colors[data.cases.indexOf(row)%3],stroke:'white','stroke-width':1});
          dot.appendChild(element('title',{},`Call ${i+1}: ${(sample*1000).toFixed(6)} ms`));
        });
      }
    });
    caption.textContent=`${rows.length} of ${data.cases.length} cases displayed · Group ${group.value} · ${label}`+
      (mode==='prediction' ? ` (${stat} of five calls)` : '')+
      '. Zero-based linear axis; scale adjusts to the selected metric and cases. The table always retains every outcome.';
  }
  for(const control of [metric,statistic,group,samples,...checks]) control.addEventListener('change',draw);
  document.getElementById('reset').addEventListener('click',()=>{
    metric.value='training'; statistic.value='median'; group.selectedIndex=0;
    samples.checked=false; checks.forEach(c=>c.checked=!c.disabled); draw();
  });
  document.getElementById('interactive').hidden=false;
  draw();
})();
"""
