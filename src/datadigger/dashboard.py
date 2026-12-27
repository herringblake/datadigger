"""Step 3 output: a self-contained HTML dashboard."""
import json
from collections import Counter
from html import escape

from .classify import answer_confidence

STYLE = """body{font:14px system-ui;margin:2em}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
.bar{display:inline-block;height:10px;background:#46a;margin-right:6px}
th[data-sort]{cursor:pointer}tr.overridden{background:#efe}select{margin:1px}"""

# The filter reads only non-select cells, so the override pickers' option labels
# do not match on every row. Overrides download as overrides.json, which report
# and export fold in when a human saves one into the run directory.
SCRIPT = """const rows=[...document.querySelectorAll('tbody.rows tr')];
const rowText=r=>[...r.cells].filter(c=>!c.querySelector('select')).map(c=>c.textContent).join(' ').toLowerCase();
filter.oninput=()=>rows.forEach(r=>r.hidden=!rowText(r).includes(filter.value.toLowerCase()));
all.onchange=()=>rows.forEach(r=>{if(!r.hidden){const b=r.querySelector('input');if(!b.disabled)b.checked=all.checked}});
const download=(name,data)=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));a.download=name;a.click()};
exportBtn.onclick=()=>download('export.json',{lines:rows.filter(r=>{const b=r.querySelector('input');return !b.disabled&&b.checked}).map(r=>JSON.parse(r.dataset.text))});
ovBtn.onclick=()=>{const out=[];rows.forEach(r=>{const ans={};r.querySelectorAll('select').forEach(s=>{if(s.value)ans[s.dataset.qid]=s.value});
if(Object.keys(ans).length)out.push({text:JSON.parse(r.dataset.text),answers:ans})});download('overrides.json',{overrides:out})};
document.querySelectorAll('tbody.rows tr').forEach(r=>r.querySelectorAll('select').forEach(s=>s.onchange=()=>r.classList.toggle('overridden',[...r.querySelectorAll('select')].some(x=>x.value))));
let sortCol=-1,sortDir=1;
document.querySelectorAll('th[data-sort]').forEach(th=>th.onclick=()=>{const i=+th.dataset.sort;sortDir=sortCol===i?-sortDir:1;sortCol=i;
rows.sort((a,b)=>{const av=a.cells[i].textContent.trim(),bv=b.cells[i].textContent.trim();return (av<bv?-1:av>bv?1:0)*sortDir});
const tb=document.querySelector('tbody.rows');rows.forEach(r=>tb.appendChild(r))});"""


def label(spec: dict, answer: dict) -> str:
    """Readable answer for one question."""
    if spec["type"] == "choice":
        return str(answer["choice"])
    if spec["type"] == "noul":
        return "yes" if answer["noul"] >= 0.5 else "no"
    levels = spec["criteria"]
    return levels[min(max(round(answer["score"]), 0), len(levels) - 1)]


def _breakdown(qid: str, spec: dict, results: list[dict]) -> str:
    answers = [r["answers"][qid] for r in results if qid in r["answers"]]
    groups: dict[str, list[float]] = {}
    for a in answers:
        groups.setdefault(label(spec, a), []).append(answer_confidence(a))
    body = "".join(
        f"<tr><td>{escape(k)}</td><td><span class=bar style='width:{300 * len(v) // len(answers)}px'></span>"
        f"{len(v)} (avg {sum(v) / len(v):.2f})</td></tr>"
        for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])))
    return f"<h3>{escape(qid)}</h3><p>{escape(spec['instructions'])}</p><table>{body}</table>"


def _override_cell(r: dict, questions: dict) -> str:
    """Category pickers for human overrides; they download as overrides.json."""
    cells = []
    for qid, spec in questions.items():
        if spec["type"] != "choice":
            continue
        current = (r["answers"].get(qid) or {}).get("choice", "")
        options = "".join(
            f"<option{' selected' if name == current else ''}>{escape(name)}</option>"
            for name in spec.get("criteria", {}))
        cells.append(f"<select data-qid='{escape(qid)}' aria-label='{escape(qid)}'>"
                     f"<option value=''>—</option>{options}</select>")
    return "".join(cells)


def _row(r: dict, questions: dict) -> str:
    shown = r["error"] or ", ".join(
        f"{qid}={label(questions[qid], a)} ({answer_confidence(a):.2f})"
        for qid, a in r["answers"].items())
    # oversized lines are over the model's max: no checkbox, resubmitting them
    # would only burn another request — but a human can still categorize them
    # through the override pickers
    box = ("<input type=checkbox disabled title='over Laya input limit; cannot be resubmitted "
           "— categorize it with the override pickers'>"
           if r.get("oversized") else "<input type=checkbox>")
    return (f'<tr data-text="{escape(json.dumps(r["text"]))}"><td>{box}</td>'
            f"<td>{r['status']}</td><td>{escape(r['text'])}</td><td>{escape(shown)}</td>"
            f"<td>{_override_cell(r, questions)}</td></tr>")


def render(results: list[dict], questions: dict) -> str:
    totals = Counter(r["status"] for r in results)
    summary = ", ".join(f"{k}: {n}" for k, n in totals.items())
    return (f"<!doctype html><meta charset=utf-8><title>datadigger</title><style>{STYLE}</style>"
            f"<h1>datadigger</h1><p>{len(results)} lines. {summary}</p>"
            + "".join(_breakdown(qid, spec, results) for qid, spec in questions.items())
            + "<h2>Lines</h2><input id=filter placeholder='Filter (e.g. uncategorized)' aria-label=Filter> "
            "<button id=exportBtn>Export selected</button><button id=ovBtn>Download overrides</button>"
            "<table><thead><tr><th><input type=checkbox id=all aria-label='Select all'>"
            "<th data-sort=1>Status<th data-sort=2>Text<th data-sort=3>Answers<th>Override"
            "</tr></thead><tbody class=rows>"
            + "".join(_row(r, questions) for r in results)
            + f"</tbody></table><script>{SCRIPT}</script>")