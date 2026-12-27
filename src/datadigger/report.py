"""Views over a run's passes: the merged per-line state, a flat CSV, and pass-to-pass diffs.

A run's ``2_results.jsonl`` is pass 1; each resubmit writes ``pass_N/2_results.jsonl``
covering the lines a human exported. Ids are per-pass, so text is the join key —
classification is deterministic per text, so matching on it is safe.
"""
import csv
import io
import json
from collections import Counter
from pathlib import Path

from .classify import answer_confidence
from .dashboard import label


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def passes(run: Path) -> list[tuple[str, list[dict]]]:
    """Each pass's rows in order, as (pass number, rows): the base run is "1"."""
    found: list[tuple[str, list[dict]]] = []
    base = run / "2_results.jsonl"
    if base.exists():
        found.append(("1", _rows(base)))
    later = sorted(run.glob("pass_*/2_results.jsonl"),
                   key=lambda p: int(p.parent.name.split("_")[1]))
    found.extend((p.parent.name.split("_")[1], _rows(p)) for p in later)
    return found


def questions_for(run: Path) -> dict:
    """The union of question specs across the run's passes, in first-seen order."""
    questions: dict = {}
    files = [run / "1_questions.json"]
    files += sorted(run.glob("pass_*/1_questions.json"),
                    key=lambda p: int(p.parent.name.split("_")[1]))
    for path in files:
        if path.exists():
            questions |= json.loads(path.read_text(encoding="utf-8"))
    return questions


def merge(rows_by_pass: list[list[dict]]) -> list[dict]:
    """One row per line: the latest pass that answered it, errors never winning.

    A later pass answers more questions, so its row supersedes an earlier
    non-error row; a row that errored (oversized, server fault) keeps whatever
    an earlier pass learned. First-seen line order is preserved.
    """
    order: list[str] = []
    best: dict[str, dict] = {}
    for rows in rows_by_pass:
        for row in rows:
            text = row["text"]
            if text not in best:
                order.append(text)
                best[text] = row
            elif row["status"] != "error" or best[text]["status"] == "error":
                best[text] = row
    return [best[text] for text in order]


def transitions(before: list[dict], after: list[dict]) -> Counter:
    """(old status, new status) counts for lines present in both passes."""
    prev = {row["text"]: row["status"] for row in before}
    counts: Counter = Counter()
    for row in after:
        if row["text"] in prev:
            counts[(prev[row["text"]], row["status"])] += 1
    return counts


def load_overrides(run: Path) -> dict:
    """The dashboard's overrides.json, if a human saved one into the run."""
    path = run / "overrides.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def apply_overrides(rows: list[dict], overrides: dict, questions: dict) -> list[dict]:
    """Fold a dashboard's human category picks into merged rows, in place.

    A human pick replaces the model's answer for that choice question; a
    non-"other" pick categorizes the line outright and clears its error — human
    judgment bypasses the confidence gate, including for lines Laya could never
    answer (oversized, failed). Unknown texts and non-choice questions are
    ignored; picking only "other" leaves the status alone.
    """
    by_text = {row["text"]: row for row in rows}
    for entry in overrides.get("overrides", []):
        row = by_text.get(entry.get("text"))
        if row is None:
            continue
        for qid, choice in (entry.get("answers") or {}).items():
            if questions.get(qid, {}).get("type") == "choice":
                row["answers"][qid] = {"choice": choice, "human": True}
        if any(a.get("human") and a.get("choice") != "other" for a in row["answers"].values()):
            row["status"] = "categorized"
            row["error"] = None
    return rows


def to_csv(rows: list[dict], questions: dict) -> str:
    """Flattened results: one row per line, one label and confidence column per question."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = ["id", "status", "text", "override"]
    for qid in questions:
        header += [qid, f"{qid}_confidence"]
    writer.writerow(header)
    for row in rows:
        line = [row["id"], row["status"], row["text"],
                "yes" if any(a.get("human") for a in row["answers"].values()) else ""]
        for qid, spec in questions.items():
            answer = row["answers"].get(qid)
            if answer is None:
                line += ["", ""]  # this pass's questions did not cover the line
            elif answer.get("human"):
                line += [label(spec, answer), ""]  # a human pick carries no probability
            else:
                line += [label(spec, answer), round(answer_confidence(answer), 4)]
        writer.writerow(line)
    return buf.getvalue()