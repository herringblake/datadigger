"""Step 2: answer the questions for each line with Laya on KITT."""
from collections.abc import Iterator
from typing import Any

from .kitt import KIPP_KEY, LAYA_MODEL, LAYA_URL, ServerError, post


class RemoteLaya:
    def predict(self, text: str, questions: dict) -> dict:
        # The KITT router needs the model name on every request; it routes
        # /v1/systemone to the laya-bf16 preset.
        return post(LAYA_URL, {"model": LAYA_MODEL, "state": text, "questions": questions},
                    KIPP_KEY)


def answer_confidence(answer: dict) -> float:
    """Laya's calibrated confidence for an answer: max(p), reported as answer_confidence.

    Falls back to the entropy-based ``confidence`` field, which older answers carry
    but which is normalised by the option count and so understates clear answers
    on questions with many options.
    """
    value = answer.get("answer_confidence")
    return value if value is not None else answer.get("confidence", 0.0)


def status(answers: dict, questions: dict, min_confidence: float) -> str:
    """Categorized if any choice question has a confident answer other than 'other'.

    Only choice answers count. Score answers rate an attribute (severity, tone) and
    noul checks are confident on nearly every line, so counting them would mark
    every line categorized and starve the resubmit loop of its signal. The gate
    reads answer_confidence (Laya's calibrated max(p)), not the entropy confidence.
    """
    for qid, answer in answers.items():
        if (questions[qid]["type"] == "choice" and answer.get("choice") != "other"
                and answer_confidence(answer) >= min_confidence):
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
