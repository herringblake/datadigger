import csv
import io
import json

import pytest

import datadigger
from datadigger import report
from test_datadigger import FakeAgent, FakeClient, q

CHOICE = {"a": {"type": "choice", "instructions": "?",
                "criteria": {"billing": "b", "other": "none of the above"}}}
NOUL = {"type": "noul", "instructions": "?"}


def row(id, text, status, answers=None, error=None, oversized=False):
    return {"id": id, "text": text, "status": status, "answers": answers or {},
            "error": error, "oversized": oversized}


def answer(choice, maxp, entropy=0.5):
    return {"choice": choice, "confidence": entropy,
            "probabilities": {"billing": maxp, "other": round(1 - maxp, 4)}}


@pytest.fixture
def run_dir(tmp_path):
    """A two-pass run: pass 1 has two lines; pass 2 re-evaluates one and gains a question."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "1_questions.json").write_text(json.dumps(CHOICE))
    (run / "2_results.jsonl").write_text("\n".join(json.dumps(r) for r in [
        row(0, "bill me", "categorized", {"a": answer("billing", 0.9)}),
        row(1, "zebra", "uncategorized", {"a": answer("other", 0.6)}),
    ]) + "\n")
    later = run / "pass_2"
    later.mkdir()
    (later / "1_questions.json").write_text(json.dumps({**CHOICE, "b": NOUL}))
    (later / "2_results.jsonl").write_text("\n".join(json.dumps(r) for r in [
        row(0, "zebra", "categorized", {"a": answer("billing", 0.85), "b": {"noul": 0.9}}),
        row(1, "too long", "error", error="ServerError: 400 too large", oversized=True),
    ]) + "\n")
    return run


def test_passes_are_in_order(run_dir):
    assert [name for name, _ in report.passes(run_dir)] == ["1", "2"]
    assert [r["text"] for _, rows in report.passes(run_dir) for r in rows] == [
        "bill me", "zebra", "zebra", "too long"]


def test_questions_union_across_passes(run_dir):
    assert list(report.questions_for(run_dir)) == ["a", "b"]


def test_merge_keeps_latest_non_error_per_line(run_dir):
    merged = {r["text"]: r for r in report.merge([rows for _, rows in report.passes(run_dir)])}
    assert merged["zebra"]["status"] == "categorized"  # pass 2 supersedes pass 1
    assert merged["zebra"]["answers"]["a"]["probabilities"]["billing"] == 0.85
    assert merged["bill me"]["status"] == "categorized"  # only pass 1 saw it
    assert merged["too long"]["status"] == "error" and merged["too long"]["oversized"]
    assert [r["text"] for r in report.merge([rows for _, rows in report.passes(run_dir)])] == [
        "bill me", "zebra", "too long"]  # first-seen order


def test_merge_lets_a_later_error_keep_an_earlier_answer(run_dir):
    """A line that errors in a later pass must not lose what an earlier pass learned."""
    earlier = [row(0, "x", "categorized", {"a": answer("billing", 0.9)})]
    later = [row(0, "x", "error", error="boom")]
    merged = report.merge([earlier, later])
    assert merged[0]["status"] == "categorized"


def test_to_csv_flattens_labels_and_confidence(run_dir):
    rows = report.merge([rows for _, rows in report.passes(run_dir)])
    table = list(csv.reader(io.StringIO(report.to_csv(rows, report.questions_for(run_dir)))))
    assert table[0] == ["id", "status", "text", "override",
                        "a", "a_confidence", "b", "b_confidence"]
    zebra = next(r for r in table[1:] if r[2] == "zebra")
    assert zebra[3] == ""  # no human override
    assert zebra[4] == "billing" and float(zebra[5]) == 0.85  # max(p), not entropy 0.5
    assert zebra[6] == "yes"  # pass 2's row also answers the new noul question
    bill = next(r for r in table[1:] if r[2] == "bill me")
    assert float(bill[5]) == 0.9
    assert bill[6] == "" and bill[7] == ""  # pass 1's row predates question b


def test_transitions_count_newly_categorized(run_dir):
    _, pass1 = report.passes(run_dir)[0]
    _, pass2 = report.passes(run_dir)[1]
    moved = report.transitions(pass1, pass2)
    assert moved == {("uncategorized", "categorized"): 1}  # only zebra is in both passes


def test_export_cli_writes_the_merged_csv(run_dir, tmp_path, capsys):
    out = tmp_path / "export.csv"
    datadigger.main(["export", "--run", str(run_dir), "--out", str(out)])
    table = list(csv.reader(io.StringIO(out.read_text())))
    assert [r[2] for r in table[1:]] == ["bill me", "zebra", "too long"]
    assert capsys.readouterr().out.strip() == str(out)


def test_export_cli_single_pass(run_dir):
    out = run_dir.parent / "one.csv"
    datadigger.main(["export", "--run", str(run_dir), "--out", str(out), "--pass", "1"])
    table = list(csv.reader(io.StringIO(out.read_text())))
    assert [r[2] for r in table[1:]] == ["bill me", "zebra"]  # pass 1 only


def test_export_cli_unknown_pass(run_dir):
    with pytest.raises(SystemExit, match="no pass 9"):
        datadigger.main(["export", "--run", str(run_dir), "--pass", "9"])


def test_export_cli_on_an_empty_run(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no results"):
        datadigger.main(["export", "--run", str(empty)])


OVERRIDES = {"overrides": [
    {"text": "zebra", "answers": {"a": "billing"}},
    {"text": "too long", "answers": {"a": "billing"}},
    {"text": "ghost line", "answers": {"a": "billing"}},  # not in the run: ignored
]}


def test_apply_overrides_categorizes_and_clears_error(run_dir):
    rows = report.merge([rows for _, rows in report.passes(run_dir)])
    report.apply_overrides(rows, OVERRIDES, report.questions_for(run_dir))
    by_text = {r["text"]: r for r in rows}
    assert by_text["zebra"]["status"] == "categorized"
    oversized = by_text["too long"]
    assert oversized["status"] == "categorized" and oversized["error"] is None
    assert oversized["oversized"] is True  # still oversized — a human just categorized it
    assert "ghost line" not in by_text


def test_apply_overrides_ignores_non_choice_questions(run_dir):
    rows = report.merge([rows for _, rows in report.passes(run_dir)])
    report.apply_overrides(rows, {"overrides": [{"text": "zebra", "answers": {"b": "x"}}]},
                           report.questions_for(run_dir))
    zebra = next(r for r in rows if r["text"] == "zebra")
    assert zebra["answers"]["b"] == {"noul": 0.9}  # untouched
    assert zebra["status"] == "categorized"  # from pass 2, not from the ignored pick


def test_apply_overrides_of_only_other_leaves_status(run_dir):
    rows = report.merge([rows for _, rows in report.passes(run_dir)])
    report.apply_overrides(rows, {"overrides": [{"text": "zebra", "answers": {"a": "other"}}]},
                           report.questions_for(run_dir))
    zebra = next(r for r in rows if r["text"] == "zebra")
    assert zebra["status"] == "categorized"  # unchanged: pass 2 had categorized it


def test_export_folds_in_overrides(run_dir, tmp_path):
    (run_dir / "overrides.json").write_text(json.dumps(OVERRIDES))
    out = tmp_path / "e.csv"
    datadigger.main(["export", "--run", str(run_dir), "--out", str(out)])
    table = list(csv.reader(io.StringIO(out.read_text())))
    by_text = {r[2]: r for r in table[1:]}
    assert by_text["too long"][1] == "categorized" and by_text["too long"][3] == "yes"
    assert by_text["too long"][4] == "billing" and by_text["too long"][5] == ""  # no probability
    assert by_text["bill me"][3] == "" and float(by_text["bill me"][5]) == 0.9


def test_report_cli_counts_human_overrides(run_dir, capsys):
    (run_dir / "overrides.json").write_text(json.dumps(OVERRIDES))
    datadigger.main(["report", "--run", str(run_dir)])
    out = capsys.readouterr().out
    assert "3 categorized (100%, 2 by human override)" in out


def test_report_cli_shows_passes_transitions_and_final_state(run_dir, capsys):
    datadigger.main(["report", "--run", str(run_dir)])
    out = capsys.readouterr().out
    assert "pass 1: 2 lines" in out
    assert "pass 2: 2 lines" in out and "1 oversized" in out
    assert "uncategorized -> categorized: 1  <- newly categorized" in out
    assert "final state: 3 unique lines — 2 categorized (66%), 0 uncategorized, 1 error" in out


def test_export_after_a_real_run_and_resubmit(tmp_path):
    """End to end: a categorized line survives into the merged export."""
    src = tmp_path / "in.txt"
    src.write_text("bill me\nzebra\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out)], FakeClient([q("a")]), FakeAgent())
    export = tmp_path / "export.json"
    export.write_text(json.dumps({"lines": ["zebra"]}))
    datadigger.main(["resubmit", str(export), "--run", str(out)], FakeClient([q("n")]), FakeAgent())
    csv_out = tmp_path / "final.csv"
    datadigger.main(["export", "--run", str(out), "--out", str(csv_out)])
    table = list(csv.reader(io.StringIO(csv_out.read_text())))
    assert table[0][:3] == ["id", "status", "text"]
    by_text = {r[2]: r for r in table[1:]}
    assert by_text["bill me"][1] == "categorized"
    assert by_text["zebra"][1] == "uncategorized"  # still "other" in pass 2