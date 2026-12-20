"""Build a standalone filterable report using only the audited scorecard."""

import csv, json
from pathlib import Path

root = Path("experiments/validation")
with (root / "scorecard.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 296
template = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TorchIsing · Solver results</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f8fa;color:#152938;font:15px/1.5 system-ui}
main{max-width:1220px;margin:auto;padding:32px 4%}h1{font-size:clamp(24px,4vw,38px);letter-spacing:-1px;margin:.4em 0}
p{max-width:82ch;color:#485f6b}small{font-weight:700;letter-spacing:1.2px;color:#076451}
section{border:1px solid #d9e1e5;border-radius:12px;background:white;padding:20px;margin-top:20px}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end}label{font-size:13px;color:#445a63;font-weight:600}
input,select{display:block;margin-top:5px;padding:8px;background:white;border:1px solid #adbec7;border-radius:6px;font:14px system-ui;color:#182c3a}
#counts{display:flex;gap:30px;flex-wrap:wrap;margin:22px 0 12px}strong{font-size:26px;display:block}
#strip{display:flex;height:12px;border-radius:6px;overflow:hidden;background:#edf1f3}
.scroll{overflow:auto;max-height:66vh}table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;font-size:14px}
th{position:sticky;top:0;background:#eef3f5;font-size:12px}th,td{padding:10px 12px;border-bottom:1px solid #e2e8ed}
td:first-child,th:first-child{text-align:left}tr:hover{background:#f0f6f7}.bad{color:#ac391b}.ok{color:#006950}
</style>
<main><small>TORCHISING &nbsp; / &nbsp; v0.4.0</small>
<h1>Where does the solver fall behind?</h1>
<p>Each row compares ten seeds. The goal is a higher or equal mean objective and a lower median time than both classic annealers. Strict wins require higher scores than both. Ties match the stronger score. All remaining rows need review.</p>
<section><div class="controls">
<label>Hardware and dataset<select id="panel"><option value="fresh">M4 Pro · public instances</option><option value="unseen">Core Ultra 9 · new instances</option></select></label>
<label>Family<select id="family"></select></label>
<label>Result<select id="status"><option value="">All results</option><option>Review</option><option>Strict win</option><option>Tied score</option></select></label>
<label>Instance<input id="search" type="search" placeholder="Filter by name"></label></div>
<div id="counts"></div><div id="strip"></div>
<p>Eight reads × 160 nominal sweeps. TorchIsing also checks pair moves, uses tabu search on small inputs and can finish early on a parity certificate. Each implementation uses its own schedule. These are observed comparisons without significance tests.</p>
</section>
<section><p>Scores are means, times are medians in milliseconds. Δ is the TorchIsing score minus the higher competing mean. The time ratio divides the faster competing median by TorchIsing’s median. Larger is better for both columns.</p>
<div class="scroll"><table><thead><tr><th>Case</th><th>N</th><th>TorchIsing</th><th>Ocean</th><th>OpenJij</th><th>Δ</th><th>TI ms</th><th>Ocean ms</th><th>OpenJij ms</th><th>Time ratio</th><th>Result</th></tr></thead><tbody id="rows"></tbody></table></div></section></main>
<script>
const data=DATASET;
const el=id=>document.getElementById(id);
const label=r=>!+r.pass?'Review':+r.delta===0?'Tied score':'Strict win';
const ratio=r=>Math.min(+r.ocean_ratio,+r.jij_ratio);
function reset(){
const families=[...new Set(data.filter(r=>r.panel===el('panel').value).map(r=>r.family))];
el('family').innerHTML='<option value="">All families</option>'+families.map(f=>'<option>'+f+'</option>').join('');
el('search').value='';el('status').value='';render()
}
function render(){
const rows=data.filter(r=>r.panel===el('panel').value&&(!el('family').value||r.family===el('family').value)&&(!el('status').value||label(r)===el('status').value)&&r.case.toLowerCase().includes(el('search').value.toLowerCase())).sort((a,b)=>+a.pass-+b.pass|| +a.delta-b.delta);
const counts=['Strict win','Tied score','Review'].map(v=>rows.filter(r=>label(r)===v).length);
el('counts').innerHTML=[rows.length,...counts].map((n,i)=>'<div><strong>'+n+'</strong>'+['Cases','Strict wins','Tied scores','Review'][i]+'</div>').join('');
el('strip').innerHTML=counts.map((n,i)=>'<div style="flex:'+n+';background:'+['#087966','#7fb7bf','#d96239'][i]+'"></div>').join('');
el('rows').innerHTML=rows.map(r=>'<tr>'+[r.case,r.n,...['hybrid','ocean','jij'].map(m=>(+r[m+'_score_mean']).toFixed(1)),(+r.delta).toFixed(1),...['hybrid','ocean','jij'].map(m=>(+r[m+'_ms_median']).toFixed(3)),ratio(r).toFixed(2)+'×',label(r)].map((v,i)=>'<td class="'+(i===10?(+r.pass?'ok':'bad'):'')+'">'+v+'</td>').join('')+'</tr>').join('');
}
el('panel').onchange=reset;
for(const id of ['family','status','search'])el(id).oninput=render;
reset()
</script></html>"""
keep = {"family", "panel", "case", "n", "delta", "pass", "ocean_ratio", "jij_ratio"}
filtered = [
    {
        k: v
        for k, v in row.items()
        if k in keep or k.endswith(("_score_mean", "_ms_median"))
    }
    for row in rows
]
(root / "explorer.html").write_text(
    template.replace(
        "DATASET", json.dumps(filtered, separators=(",", ":")).replace("<", r"\u003c")
    )
)
