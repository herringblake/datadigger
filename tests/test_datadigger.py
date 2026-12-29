import json
import pytest

import datadigger
from datadigger.classify import answer_confidence, classify, status
from datadigger.dashboard import render
from datadigger.providers import ServerError
from datadigger.llm import Question, QuestionSet, generate_questions


class FakeClient:
    """Stands in for ask_claude: records prompts, returns canned questions."""

    def __init__(self, questions, error=None):
        self.prompts, self.questions, self.error = [], questions, error

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise RuntimeError(self.error)
        return QuestionSet(questions=self.questions)


def q(qid, type="choice", options=("billing",)):
    return Question(id=qid, type=type, instructions="?", options=[{"label": o, "description": o} for o in options])


class FakeAgent:
    def predict(self, text, questions):
        if "boom" in text:
            raise RuntimeError("boom")
        answers = {}
        for qid, spec in questions.items():
            if spec["type"] == "choice":
                label = "billing" if "bill" in text else "other"
                answers[qid] = {"choice": label, "confidence": 0.95}
            elif spec["type"] == "noul":
                answers[qid] = {"noul": 0.8, "confidence": 0.95}
            else:
                answers[qid] = {"score": 1, "confidence": 0.95}
        return {"answers": answers, "usage": {}}


def test_limit_other_and_unique_ids():
    client = FakeClient([q("a"), q("a"), q("old"), q("b", "noul", ()), q("c")])
    got = generate_questions(["x"], 2, {"old": {}}, client)
    assert list(got) == ["a", "b"]
    assert "other" in got["a"]["criteria"]
    assert "Existing questions" in client.prompts[0]


def test_requires_a_choice_question_on_first_pass():
    with pytest.raises(RuntimeError):
        generate_questions(["x"], 5, {}, FakeClient([q("b", "noul", ())]))


def test_refusal_raises():
    with pytest.raises(RuntimeError):
        generate_questions(["x"], 5, {}, FakeClient([q("a")], error="refusal"))


def test_statuses():
    questions = generate_questions(["x"], 5, {}, FakeClient([q("a")]))
    got = [r["status"] for r in classify(["bill", "zebra", "boom"], questions, FakeAgent(), 0.8)]
    assert got == ["categorized", "uncategorized", "error"]
    weak = {"a": {"choice": "billing", "confidence": 0.6}}
    assert status(weak, questions, 0.8) == "uncategorized"
    assert status(weak, questions, 0.5) == "categorized"


def test_status_gates_on_calibrated_answer_confidence():
    """answer_confidence is Laya's calibrated max(p); entropy confidence understates
    clear answers on questions with many options, so it must not be the gate."""
    questions = generate_questions(["x"], 5, {}, FakeClient([q("a")]))
    many_options = {"a": {"choice": "billing", "confidence": 0.55, "answer_confidence": 0.9}}
    assert status(many_options, questions, 0.8) == "categorized"
    low_max = {"a": {"choice": "billing", "confidence": 0.99, "answer_confidence": 0.4}}
    assert status(low_max, questions, 0.8) == "uncategorized"


def test_status_reads_max_probability_when_the_server_reports_no_answer_confidence():
    """Some System One endpoints report no answer_confidence; max(p) over the
    answer's probabilities is the calibrated metric the gate was designed around."""
    questions = generate_questions(["x"], 5, {}, FakeClient([q("a")]))
    clear = {"a": {"choice": "billing", "confidence": 0.55,
                   "probabilities": {"billing": 0.9, "zebra": 0.05, "c": 0.02,
                                     "d": 0.01, "e": 0.01, "f": 0.01}}}
    assert status(clear, questions, 0.8) == "categorized"
    weak = {"a": {"choice": "billing", "confidence": 0.5,
                  "probabilities": {"billing": 0.45, "zebra": 0.4, "c": 0.1,
                                    "d": 0.03, "e": 0.01, "f": 0.01}}}
    assert status(weak, questions, 0.8) == "uncategorized"


def test_answer_confidence_preference():
    """A reported answer_confidence wins; else max(p); else the entropy confidence."""
    assert answer_confidence({"answer_confidence": 0.7, "confidence": 0.5,
                              "probabilities": {"a": 0.9}}) == 0.7
    assert answer_confidence({"confidence": 0.5, "probabilities": {"a": 0.3, "b": 0.6}}) == 0.6
    assert answer_confidence({"confidence": 0.42}) == 0.42


def test_score_and_noul_answers_do_not_categorize():
    """Scores rate an attribute and noul checks pass on every line; only choices count."""
    questions = generate_questions(["x"], 5, {},
                                   FakeClient([q("a"), q("s", "score", ("low", "high")),
                                               q("n", "noul", ())]))
    answers = {"s": {"score": 1, "confidence": 0.99, "answer_confidence": 0.99},
               "n": {"noul": 0.9, "confidence": 0.99, "answer_confidence": 0.99}}
    assert status(answers, questions, 0.8) == "uncategorized"


def test_parallel_classification_matches_serial():
    """Workers change speed, not results: same rows, same order, same statuses."""
    questions = generate_questions(["x"], 5, {}, FakeClient([q("a")]))
    lines = ["bill me", "zebra", "boom", "bill again"]
    serial = list(classify(lines, questions, FakeAgent(), 0.8))
    parallel = list(classify(lines, questions, FakeAgent(), 0.8, workers=4))
    assert parallel == serial


def test_dead_server_stops_a_parallel_run():
    """A fatal status raises even with workers, cancelling the lines not yet started."""
    class Dead:
        def predict(self, text, questions):
            raise ServerError("unauthorized", 401)

    with pytest.raises(RuntimeError):
        list(classify(["x", "y", "z"], {}, Dead(), 0.8, workers=2))


def test_workers_flag_runs_the_run(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("bill me\nzebra\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out), "--workers", "3"],
                    FakeClient([q("a")]), FakeAgent())
    rows = (out / "2_results.jsonl").read_text().splitlines()
    assert [json.loads(r)["id"] for r in rows] == [0, 1]  # order survives the workers


def test_resubmit_prompt_asks_for_a_choice_question():
    client = FakeClient([q("a")])
    generate_questions(["x"], 5, {"old": {"type": "choice"}}, client)
    assert "at least one choice question" in client.prompts[0]


def test_dashboard_escapes_hostile_input():
    evil = "</script><img src=x onerror=alert(1)>"
    page = render([{"id": 0, "text": evil, "status": "error", "answers": {}, "error": evil}], {})
    assert evil not in page and "<img" not in page


def test_dashboard_disables_oversized_rows():
    """An oversized line can never be categorized: no checkbox to select it."""
    row = {"id": 0, "text": "x", "status": "error", "answers": {}, "error": "too large",
           "oversized": True}
    assert "<input type=checkbox disabled" in render([row], {})
    normal = render([{"id": 0, "text": "y", "status": "categorized", "answers": {}, "error": None}], {})
    assert "<input type=checkbox disabled" not in normal


CHOICE_SPEC = {"a": {"type": "choice", "instructions": "?",
                     "criteria": {"billing": "b", "other": "none of the above"}}}


def test_dashboard_shows_calibrated_confidence_per_answer():
    row = {"id": 0, "text": "x", "status": "uncategorized",
           "answers": {"a": {"choice": "billing", "confidence": 0.55,
                             "probabilities": {"billing": 0.9, "other": 0.1}}}, "error": None}
    page = render([row], CHOICE_SPEC)
    assert "a=billing (0.90)" in page  # max(p), not the 0.55 entropy confidence
    assert "(avg 0.90)" in page  # the breakdown shows the average per label


def test_dashboard_offers_override_pickers_for_choice_questions():
    row = {"id": 0, "text": "x", "status": "uncategorized",
           "answers": {"a": {"choice": "other", "confidence": 0.5}}, "error": None}
    page = render([row], CHOICE_SPEC)
    assert "<select data-qid='a'" in page
    assert "<option selected>other</option>" in page  # current answer preselected
    assert "Download overrides" in page
    # sortable headers and the overrides download button are the QoL wiring
    assert "th data-sort=1" in page and "ovBtn" in page


def test_run_then_resubmit(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("bill me\n\nzebra\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out)], FakeClient([q("a")]), FakeAgent())
    assert len((out / "2_results.jsonl").read_text().splitlines()) == 2
    assert (out / "3_new_questions.json").exists() and (out / "dashboard.html").exists()
    export = tmp_path / "export.json"
    export.write_text(json.dumps({"lines": ["zebra"]}))
    datadigger.main(["resubmit", str(export), "--run", str(out)], FakeClient([q("n")]), FakeAgent())
    rows = (out / "pass_2" / "2_results.jsonl").read_text().splitlines()
    assert [json.loads(r)["text"] for r in rows] == ["zebra"]
    assert set(json.loads((out / "pass_2" / "1_questions.json").read_text())) == {"a"}


def test_resubmit_skips_oversized_lines(tmp_path):
    """Lines that hit Laya's input limit can never be categorized; resubmit
    drops them even if the export somehow carries them."""
    src = tmp_path / "in.txt"
    src.write_text("bill me\nzebra\n")
    out = tmp_path / "run"
    datadigger.main(["run", str(src), "--out", str(out)], FakeClient([q("a")]), FakeAgent())
    results = out / "2_results.jsonl"  # mark the zebra row oversized, as a 400 would
    rows = [json.loads(r) for r in results.read_text().splitlines()]
    rows[1]["oversized"] = True
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    export = tmp_path / "export.json"
    export.write_text(json.dumps({"lines": ["zebra", "bill me"]}))
    datadigger.main(["resubmit", str(export), "--run", str(out)], FakeClient([q("n")]), FakeAgent())
    passed = [json.loads(r)["text"] for r in (out / "pass_2" / "2_results.jsonl").read_text().splitlines()]
    assert passed == ["bill me"]
