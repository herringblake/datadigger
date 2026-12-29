"""datadigger: classify lines of text with LLM-written questions and Laya."""
import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from . import preflight, report
from .classify import RemoteLaya, classify
from .dashboard import render
from .providers import ServerError
from .llm import ask_llm, generate_questions


def _sample(lines: list[str], size: int, seed: int | None) -> list[str]:
    return random.Random(seed).sample(lines, min(size, len(lines)))


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _process(lines: list[str], questions: dict, out: Path, args: argparse.Namespace,
             ask: Any, agent: Any) -> None:
    """Steps 2 and 3."""
    _save(out / "1_questions.json", questions)
    agent = agent or RemoteLaya()
    results = []
    with (out / "2_results.jsonl").open("w", encoding="utf-8") as sink:
        for row in classify(lines, questions, agent, args.min_confidence, args.workers):
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            results.append(row)
            print(f"\r{len(results)}/{len(lines)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    # written before the step 3 LLM call so a failure there still leaves a dashboard
    (out / "dashboard.html").write_text(render(results, questions), encoding="utf-8")
    missed = [r["text"] for r in results if r["status"] != "categorized"]
    new = generate_questions(_sample(missed, args.sample, args.seed), args.limit,
                             questions, ask) if missed else {}
    _save(out / "3_new_questions.json", new)
    print(f"{len(results)} lines, {len(missed)} not categorized, {len(new)} new questions")
    print(out / "dashboard.html")


def _run(args: argparse.Namespace, ask: Any, agent: Any) -> None:
    text = args.input.read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        sys.exit(f"{args.input} has no non-blank lines")
    out = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    if (out / "1_questions.json").exists():
        sys.exit(f"{out} already holds a run; pick another --out")
    out.mkdir(parents=True, exist_ok=True)
    questions = generate_questions(_sample(lines, args.sample, args.seed), args.limit, {}, ask)
    _process(lines, questions, out, args, ask, agent)


def _oversized_texts(run: Path) -> set[str]:
    """Texts that already hit Laya's input limit somewhere in this run's history.

    The limit is the model's max, so these lines can never be categorized and
    resubmitting them would only burn another request per pass.
    """
    bad: set[str] = set()
    paths = [run / "2_results.jsonl", *sorted(run.glob("pass_*/2_results.jsonl"))]
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            row = json.loads(line)
            if row.get("oversized"):
                bad.add(row["text"])
    return bad


def _resubmit(args: argparse.Namespace, ask: Any, agent: Any) -> None:
    lines = json.loads(args.export.read_text(encoding="utf-8"))["lines"]
    if not lines:
        sys.exit("the export holds no lines")
    bad = _oversized_texts(args.run)
    kept = [t for t in lines if t not in bad]
    if len(kept) != len(lines):
        print(f"skipped {len(lines) - len(kept)} line(s) over Laya's input limit",
              file=sys.stderr)
        if not kept:
            sys.exit("every exported line is over Laya's input limit")
        lines = kept
    passes = sorted(args.run.glob("pass_*"), key=lambda p: int(p.name.split("_")[1]))
    last = passes[-1] if passes else args.run
    questions = json.loads((last / "1_questions.json").read_text(encoding="utf-8"))
    new_file = last / "3_new_questions.json"
    if new_file.exists():
        questions |= json.loads(new_file.read_text(encoding="utf-8"))
    out = args.run / f"pass_{int(last.name.split('_')[1]) + 1 if passes else 2}"
    out.mkdir()
    _process(lines, questions, out, args, ask, agent)


def _export(args: argparse.Namespace, ask: Any, agent: Any) -> None:
    found = report.passes(args.run)
    if not found:
        sys.exit(f"{args.run} holds no results")
    questions = report.questions_for(args.run)
    if args.pass_num is not None:
        wanted = [rows for name, rows in found if name == str(args.pass_num)]
        if not wanted:
            sys.exit(f"{args.run} has no pass {args.pass_num}")
        rows = wanted[0]  # a single pass is a historical snapshot: no overrides
    else:
        rows = report.apply_overrides(report.merge([rows for _, rows in found]),
                                      report.load_overrides(args.run), questions)
    text = report.to_csv(rows, questions)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(args.out)
    else:
        sys.stdout.write(text)


def _report(args: argparse.Namespace, ask: Any, agent: Any) -> None:
    found = report.passes(args.run)
    if not found:
        sys.exit(f"{args.run} holds no results")
    for name, rows in found:
        counts = Counter(row["status"] for row in rows)
        summary = ", ".join(f"{status}: {n}" for status, n in sorted(counts.items()))
        oversized = sum(bool(row.get("oversized")) for row in rows)
        note = f" ({oversized} oversized)" if oversized else ""
        print(f"pass {name}: {len(rows)} lines — {summary}{note}")
    for (name_a, rows_a), (name_b, rows_b) in zip(found, found[1:]):
        moved = report.transitions(rows_a, rows_b)
        if not moved:
            continue
        print(f"pass {name_a} -> pass {name_b} ({sum(moved.values())} lines re-evaluated):")
        for (before, after), n in sorted(moved.items(), key=lambda item: -item[1]):
            gained = "  <- newly categorized" if after == "categorized" != before else ""
            print(f"  {before} -> {after}: {n}{gained}")
    questions = report.questions_for(args.run)
    merged = report.apply_overrides(report.merge([rows for _, rows in found]),
                                    report.load_overrides(args.run), questions)
    counts = Counter(row["status"] for row in merged)
    done = counts["categorized"]
    human = sum(any(a.get("human") for a in row["answers"].values()) for row in merged)
    note = f", {human} by human override" if human else ""
    print(f"final state: {len(merged)} unique lines — {done} categorized "
          f"({done * 100 // len(merged)}%{note}), {counts['uncategorized']} uncategorized, "
          f"{counts['error']} error")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None, ask: Any = None, agent: Any = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--limit", type=_positive, default=10, help="max questions per LLM pass")
    common.add_argument("--sample", type=_positive, default=50, help="lines shown to the LLM")
    common.add_argument("--seed", type=int)
    common.add_argument("--min-confidence", type=float, default=0.8,
                        help="choice confidence (0-1) needed to count a line as categorized")
    common.add_argument("--workers", type=_positive, default=4,
                        help="lines answered by Laya at once (the provider may queue them, so "
                        "more workers mostly just wait)")
    common.add_argument("--preflight", action="store_true",
                        help="GET /health on both model servers first and fail fast if one is unreachable")
    parser = argparse.ArgumentParser(prog="datadigger", description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run", parents=[common], help="classify a newline-delimited file")
    run.add_argument("input", type=Path)
    run.add_argument("--out", type=Path)
    run.set_defaults(handler=_run)
    again = commands.add_parser("resubmit", parents=[common], help="rerun lines exported from a dashboard")
    again.add_argument("export", type=Path)
    again.add_argument("--run", type=Path, required=True)
    again.set_defaults(handler=_resubmit)
    summary = commands.add_parser("report", help="summarize a run's passes and convergence")
    summary.add_argument("--run", type=Path, required=True)
    summary.set_defaults(handler=_report)
    flatten = commands.add_parser("export", help="write a run's results as a flat CSV")
    flatten.add_argument("--run", type=Path, required=True)
    flatten.add_argument("--out", type=Path, help="write here instead of stdout")
    flatten.add_argument("--pass", type=int, dest="pass_num", metavar="N",
                         help="export only pass N instead of merging all passes")
    flatten.set_defaults(handler=_export)
    args = parser.parse_args(argv)
    if getattr(args, "preflight", False):
        # before any work: a dead server should cost seconds, not a full run's retries
        try:
            for line in preflight.check():
                print(line, file=sys.stderr)
        except ServerError as exc:
            sys.exit(str(exc))
    ask = ask or ask_llm
    args.handler(args, ask, agent)
