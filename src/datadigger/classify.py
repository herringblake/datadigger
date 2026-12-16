"""Step 2: answer the questions for each line with the Laya server on KITT."""
from collections.abc import Iterator
from typing import Any

from .kitt import LAYA_KEY, LAYA_URL, ServerError, post


class RemoteLaya:
    def predict(self, text: str, questions: dict) -> dict:
        return post(LAYA_URL, {"state": text, "questions": questions}, LAYA_KEY)


def status(answers: dict, questions: dict, min_confidence: float) -> str:
    """Categorized if any choice question has a confident answer other than 'other'."""
    for qid, answer in answers.items():
        if (questions[qid]["type"] == "choice" and answer["confidence"] >= min_confidence
                and answer["choice"] != "other"):
            return "categorized"
    return "uncategorized"


def classify(lines: list[str], questions: dict, agent: Any,
             min_confidence: float) -> Iterator[dict]:
    for number, text in enumerate(lines):
        row = {"id": number, "text": text, "status": "error", "answers": {}, "error": None}
        try:
            out = agent.predict(text, questions)
            row["answers"] = out["answers"]
            row["status"] = status(out["answers"], questions, min_confidence)
        except Exception as exc:  # one bad line must not stop the run
            # ...but a dead server or bad key must: only these statuses can be one line's fault
            if isinstance(exc, ServerError) and exc.code not in (413, 500):
                raise
            row["error"] = f"{type(exc).__name__}: {exc}"
        yield row
