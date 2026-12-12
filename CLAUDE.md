# Project Overview
The primary purpose of this is to present a stream of unstructured data for analysis and classification. The process should work in two steps. The first step will utilize a traditional llm to generate a set of evaluation criteria. The evaluation criteria fed into a local Laya agent for catagorization of the data. The result should be data that be acted against programatically.

# Project Rules
- Language: Python 3
- Run scripts and tests inside the project's virtual environment
- Keep functions small, readable, and typed where helpful
- Write unit tests with `pytest` and run them after changes

# Agentic Workflow Rules
- Before writing code for multi-file changes, inspect the codebase and present a brief plan.
- Implement changes in small, testable increments.
- After editing Python files, automatically run `pytest` via the virtual environment to verify your work.
- If a test or command fails, read the error output, diagnose the root cause, and fix it before finishing.

# Process Flow

1) First Step : Pass to LLM
   i) Test with random sampling of data
   ii) Claude Hiku 5.5 Medium
   iii) Response should be a list of questions formatted for laya
2) Second Step: Pass to Laya (latest)
   i) Data and generated questions will be sent to Laya
   ii) Laya response will saved
3) Third Step: LLM evaluate response 
   i) Claude Hiku 5.5 Medium
   ii) error will have the content reevalulated for additional questions
   iii) uncategorized strings will be reevaluated for additional questions
   iv) generate a html dashboard showing each question and breaking down the results.
   v) The results can be re-submitted by a human to Step 2-3 for further evaluation and catagorization.


* Input file is split by newline and loaded into an array of strings[] 
* CLI interface
* Output of each step is saved as separate file
* Generated Question Limit for each pass at the LLM is adjustable with a default value of 10

# Commands
- `uv sync` to set up, `uv run pytest` to test, `uv run pytest tests/test_datadigger.py::test_statuses` for one test
- `uv run datadigger run FILE` / `uv run datadigger resubmit export.json --run DIR` (see README.md)

# Architecture
`src/datadigger/`: `__init__.py` (CLI and pass orchestration), `llm.py` (Claude questions via claude-agent-sdk with no tools, converted to Laya's format),
`classify.py` (Laya per line, status rule), `dashboard.py` (static HTML; its Export button feeds `resubmit`).
- Tests inject a fake `ask` function and Laya agent through `main(argv, client, agent)`; no network or weights needed.
- `laya.Agent()` loads the Vega engine. Gate on each answer's `route`, not `confidence`.
