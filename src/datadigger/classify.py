"""Step 2: answer the questions for each line with a local Laya agent."""
from collections.abc import Iterator
from typing import Any


def status(answers: dict, questions: dict) -> str:
    """Categorized if any choice question has a confident answer other than 'other'."""
    for qid, answer in answers.items():
        if (questions[qid]["type"] == "choice" and answer["route"] == "auto"
                and answer["choice"] != "other"):
            return "categorized"
    return "uncategorized"


def classify(lines: list[str], questions: dict, agent: Any) -> Iterator[dict]:
    for number, text in enumerate(lines):
        row = {"id": number, "text": text, "status": "error", "answers": {}, "error": None}
        try:
            out = agent.predict(text, questions)
            if out["usage"].get("truncated"):
                row["error"] = "line too long: Laya truncated it"
            else:
                row["answers"] = out["answers"]
                row["status"] = status(out["answers"], questions)
        except Exception as exc:  # one bad line must not stop the run
            row["error"] = f"{type(exc).__name__}: {exc}"
        yield row
