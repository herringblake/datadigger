import json
import pytest

import datadigger
from datadigger.classify import classify, status
from datadigger.dashboard import render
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
                answers[qid] = {"choice": label, "route": "auto"}
            elif spec["type"] == "noul":
                answers[qid] = {"noul": 0.8, "route": "auto"}
            else:
                answers[qid] = {"score": 1, "route": "auto"}
        return {"answers": answers, "usage": {"truncated": "long" in text}}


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
    got = [r["status"] for r in classify(["bill", "zebra", "boom", "long bill"], questions, FakeAgent())]
    assert got == ["categorized", "uncategorized", "error", "error"]
    assert status({"a": {"choice": "billing", "route": "review"}}, questions) == "uncategorized"


def test_dashboard_escapes_hostile_input():
    evil = "</script><img src=x onerror=alert(1)>"
    page = render([{"id": 0, "text": evil, "status": "error", "answers": {}, "error": evil}], {})
    assert evil not in page and "<img" not in page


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
