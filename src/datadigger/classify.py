"""Step 2: answer the questions for each line with Laya on KITT."""
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from .kitt import KIPP_KEY, LAYA_MODEL, LAYA_URL, ServerError, post


class RemoteLaya:
    def predict(self, text: str, questions: dict) -> dict:
        # The KITT router needs the model name on every request; it routes
        # /v1/systemone to the laya-bf16 preset.
        return post(LAYA_URL, {"model": LAYA_MODEL, "state": text, "questions": questions},
                    KIPP_KEY)


def answer_confidence(answer: dict) -> float:
    """The calibrated confidence for an answer: Laya's max(p).

    The old laya-serve reported it as ``answer_confidence``; KITT's systemone
    endpoint does not, so it is computed from the answer's ``probabilities`` —
    verified identical to the reported values on historical answers. The
    entropy-based ``confidence`` field is the last resort: it is normalised by
    the option count and so understates clear answers on questions with many
    options.
    """
    value = answer.get("answer_confidence")
    if value is not None:
        return value
    probabilities = answer.get("probabilities")
    if probabilities:
        return max(probabilities.values())
    return answer.get("confidence", 0.0)


def status(answers: dict, questions: dict, min_confidence: float) -> str:
    """Categorized if any choice question has a confident answer other than 'other'.

    Only choice answers count. Score answers rate an attribute (severity, tone) and
    noul checks are confident on nearly every line, so counting them would mark
    every line categorized and starve the resubmit loop of its signal. The gate
    reads the calibrated max(p) (``answer_confidence`` when reported, else computed
    from the answer's probabilities), not the entropy confidence.
    """
    for qid, answer in answers.items():
        if (questions[qid]["type"] == "choice" and answer.get("choice") != "other"
                and answer_confidence(answer) >= min_confidence):
            return "categorized"
    return "uncategorized"


def _answer(number: int, text: str, questions: dict, agent: Any, min_confidence: float) -> dict:
    """One line's row: answers plus status, or the error that stopped them."""
    row = {"id": number, "text": text, "status": "error", "answers": {}, "error": None,
           "oversized": False}
    try:
        out = agent.predict(text, questions)
        row["answers"] = out["answers"]
        row["status"] = status(out["answers"], questions, min_confidence)
    except Exception as exc:  # one bad line must not stop the run
        # ...but a dead server or bad key must. Laya rejects an oversized state
        # with 400 "input ... is too large" (the state must fit one physical
        # batch); that is the line's fault, not the run's. Any other 400 is a
        # request-format bug that would fail every line the same way: stop.
        oversized = isinstance(exc, ServerError) and (
            exc.code == 413 or (exc.code == 400 and "too large" in str(exc)))
        if not oversized and isinstance(exc, ServerError) and exc.code not in (413, 500):
            raise
        row["error"] = f"{type(exc).__name__}: {exc}"
        # over the input limit means over the model's max: retrying can never
        # succeed, so resubmit skips these lines
        row["oversized"] = oversized
    return row


def classify(lines: list[str], questions: dict, agent: Any,
             min_confidence: float, workers: int = 1) -> Iterator[dict]:
    """Answer the questions for each line, yielding rows in line order.

    ``workers`` answers several lines at once; the KITT router queues them, so
    modest concurrency is the point — more workers only pile up at the server.
    A fatal server failure still stops the run: it raises as its line comes up
    and lines that have not started are cancelled.
    """
    if workers <= 1:
        for number, text in enumerate(lines):
            yield _answer(number, text, questions, agent, min_confidence)
        return
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        answer = partial(_answer, questions=questions, agent=agent,
                         min_confidence=min_confidence)
        for row in pool.map(answer, range(len(lines)), lines):
            yield row
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
