#!/usr/bin/env python3
"""Lists a SonarCloud analysis's open issues as a Markdown table, most severe first, for triage.

Usage: SONAR_TOKEN=... sonar-issues.py <project key> (--branch NAME | --pull-request N) [--report-task FILE]

With --report-task (the scanner's .scannerwork/report-task.txt) it first waits for SonarCloud to finish processing that
analysis, so the list is the one the analysis produced, and adds the quality gate's verdict. The table goes to the file
named by GITHUB_STEP_SUMMARY, or to standard output when that is not set. The token is sent only in a header.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HOST = os.environ.get("SONAR_HOST_URL", "https://sonarcloud.io").rstrip("/")
# SonarCloud returns at most 10,000 issues to a search, 500 a page.
PAGE_SIZE = 500
MAX_ISSUES = 10_000
# A job summary holds at most 1 MiB; the table stops short of it.
MAX_SUMMARY_BYTES = 900_000
WAIT_SECONDS = 900

IMPACT_RANK = {"BLOCKER": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
SEVERITY_RANK = {"BLOCKER": 0, "CRITICAL": 1, "MAJOR": 2, "MINOR": 3, "INFO": 4}


class SonarError(Exception):
    pass


def get(path: str, params: dict[str, str]) -> dict:
    request = urllib.request.Request(
        f"{HOST}/{path}?{urllib.parse.urlencode(params)}",
        headers={"Authorization": f"Bearer {os.environ['SONAR_TOKEN']}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            detail = "; ".join(e.get("msg", "") for e in json.load(error)["errors"])
        except (ValueError, KeyError, TypeError):
            detail = error.reason
        raise SonarError(f"GET {path}: HTTP {error.code}: {detail}") from None
    except urllib.error.URLError as error:
        raise SonarError(f"GET {path}: {error.reason}") from None


def wait_for(report_task: str) -> str:
    """Waits until SonarCloud has processed the analysis; returns its analysis id."""
    with open(report_task, encoding="utf-8") as file:
        task = dict(line.rstrip("\n").split("=", 1) for line in file if "=" in line)
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        status = get("api/ce/task", {"id": task["ceTaskId"]})["task"]
        if status["status"] == "SUCCESS":
            return status["analysisId"]
        if status["status"] in ("FAILED", "CANCELED"):
            raise SonarError(f"SonarCloud did not process the analysis: {status.get('errorMessage', status['status'])}")
        if time.monotonic() > deadline:
            raise SonarError(f"SonarCloud had not processed the analysis after {WAIT_SECONDS} s")
        time.sleep(5)


def issues(scope: dict[str, str]) -> tuple[list[dict], int]:
    found: list[dict] = []
    total = 0
    page = 1
    while True:
        data = get("api/issues/search", {**scope, "resolved": "false", "ps": str(PAGE_SIZE), "p": str(page)})
        total = data["paging"]["total"]
        found.extend(data["issues"])
        if not data["issues"] or len(found) >= min(total, MAX_ISSUES):
            return found, total
        page += 1


def rank(issue: dict) -> tuple:
    # The worst impact first; an issue without impacts ranks by its severity, which maps onto the same five steps.
    legacy = SEVERITY_RANK.get(issue.get("severity", ""), 5)
    impacts = issue.get("impacts") or []
    worst = min((IMPACT_RANK.get(i["severity"], 5) for i in impacts), default=legacy)
    return (worst, legacy, issue["component"], issue.get("line", 0))


def severity(issue: dict) -> str:
    impacts = sorted(issue.get("impacts") or [], key=lambda i: IMPACT_RANK.get(i["severity"], 5))
    if impacts:
        return ", ".join(f"{i['severity'].title()} {i['softwareQuality'].lower()}" for i in impacts)
    return issue.get("severity", "").title()


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--branch")
    which.add_argument("--pull-request")
    parser.add_argument("--report-task")
    args = parser.parse_args()
    if not os.environ.get("SONAR_TOKEN"):
        print("::error::SONAR_TOKEN is empty: the SonarCloud token is not available to this run.", file=sys.stderr)
        return 1

    if args.branch:
        scope, label = {"branch": args.branch}, f"branch `{args.branch}`"
    else:
        scope, label = {"pullRequest": args.pull_request}, f"pull request #{args.pull_request}"
    link = f"{HOST}/project/issues?" + urllib.parse.urlencode({"id": args.project, **scope, "resolved": "false"})

    try:
        gate = ""
        if args.report_task:
            analysis = wait_for(args.report_task)
            verdict = get("api/qualitygates/project_status", {"analysisId": analysis})["projectStatus"]["status"]
            gate = f"Quality gate: **{verdict}**. "
        found, total = issues({"componentKeys": args.project, **scope})
    except SonarError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1

    found.sort(key=rank)
    prefix = f"{args.project}:"
    lines = [
        f"## SonarCloud: {total} open issue{'' if total == 1 else 's'} on {label}",
        "",
        f"{gate}[Open them in SonarCloud]({link}).",
        "",
    ]
    if found:
        lines += ["| Severity | Rule | File | Message |", "| --- | --- | --- | --- |"]
        size = sum(len(line) + 1 for line in lines)
        shown = 0
        for issue in found:
            where = issue["component"].removeprefix(prefix)
            if issue.get("line"):
                where += f":{issue['line']}"
            row = f"| {severity(issue)} | `{issue['rule']}` | `{cell(where)}` | {cell(issue.get('message', ''))} |"
            size += len(row.encode()) + 1
            if size > MAX_SUMMARY_BYTES:
                break
            lines.append(row)
            shown += 1
        if shown < total:
            # Past 10,000 issues the search stops, so the rows are the most severe of those it returned.
            lines += ["", f"The table shows {shown} of the {total}; SonarCloud has them all."]

    text = "\n".join(lines) + "\n"
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
