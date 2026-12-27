"""Step 3 output: a self-contained HTML dashboard."""
import json
from collections import Counter
from html import escape

STYLE = """body{font:14px system-ui;margin:2em}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
.bar{display:inline-block;height:10px;background:#46a;margin-right:6px}"""

SCRIPT = """const rows=[...document.querySelectorAll('tbody.rows tr')];
filter.oninput=()=>rows.forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(filter.value.toLowerCase()));
all.onchange=()=>rows.forEach(r=>{if(!r.hidden){const b=r.querySelector('input');if(!b.disabled)b.checked=all.checked}});
exportBtn.onclick=()=>{const lines=rows.filter(r=>{const b=r.querySelector('input');return !b.disabled&&b.checked}).map(r=>JSON.parse(r.dataset.text));
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({lines})],{type:'application/json'}));
a.download='export.json';a.click()};"""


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
    counts = Counter(label(spec, a) for a in answers)
    body = "".join(
        f"<tr><td>{escape(k)}</td><td><span class=bar style='width:{300 * n // len(answers)}px'></span>{n}</td></tr>"
        for k, n in counts.most_common())
    return f"<h3>{escape(qid)}</h3><p>{escape(spec['instructions'])}</p><table>{body}</table>"


def _row(r: dict, questions: dict) -> str:
    shown = r["error"] or ", ".join(
        f"{qid}={label(questions[qid], a)}" for qid, a in r["answers"].items())
    # oversized lines are over the model's max: no checkbox, they can never be
    # categorized, and resubmitting them would only burn another request
    box = ("<input type=checkbox disabled title='over Laya input limit; can never be categorized'>"
           if r.get("oversized") else "<input type=checkbox>")
    return (f'<tr data-text="{escape(json.dumps(r["text"]))}"><td>{box}</td>'
            f"<td>{r['status']}</td><td>{escape(r['text'])}</td><td>{escape(shown)}</td></tr>")


def render(results: list[dict], questions: dict) -> str:
    totals = Counter(r["status"] for r in results)
    summary = ", ".join(f"{k}: {n}" for k, n in totals.items())
    return (f"<!doctype html><meta charset=utf-8><title>datadigger</title><style>{STYLE}</style>"
            f"<h1>datadigger</h1><p>{len(results)} lines. {summary}</p>"
            + "".join(_breakdown(qid, spec, results) for qid, spec in questions.items())
            + "<h2>Lines</h2><input id=filter placeholder='Filter (e.g. uncategorized)' aria-label=Filter> "
            "<button id=exportBtn>Export selected</button><table><tr><th><input type=checkbox id=all aria-label='Select all'>"
            "<th>Status<th>Text<th>Answers</tr><tbody class=rows>"
            + "".join(_row(r, questions) for r in results)
            + f"</tbody></table><script>{SCRIPT}</script>")
