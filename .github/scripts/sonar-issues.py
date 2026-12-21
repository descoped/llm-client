#!/usr/bin/env python3
"""Applies a project's triage file to a SonarCloud analysis, then lists its open issues as a Markdown table.

Usage: SONAR_TOKEN=... sonar-issues.py <project key> (--branch NAME | --pull-request N) [--report-task FILE]
                                       [--triage FILE] [--language NAME]

With --report-task (the scanner's .scannerwork/report-task.txt) it first waits for SonarCloud to finish processing that
analysis, so the list is the one the analysis produced, and adds the quality gate's verdict.

With --triage it then marks each issue the file lists that is still open as a false positive, with the file's reason
(the proof) as the issue's comment. Every other finding is fixed in the code, so there is no other resolution. The
file is a JSON list of entries, each exactly
    {"key": "<issue key>", "rule": "<rule>", "file": "<path>", "resolution": "falsepositive",
     "reason": "<one line>"}
An entry is applied only when the open issue's rule and file are the ones it names; otherwise the run fails, so a stale
or mistyped entry never marks another issue. An entry whose issue is not open in this analysis is left alone.

The table, under a heading that names --language, shows the issues still open, most severe first. It goes to the file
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
# Issue keys asked for in one search, which keeps its URL short.
KEYS_PER_SEARCH = 100
# A job summary holds at most 1 MiB; the table stops short of it.
MAX_SUMMARY_BYTES = 900_000
WAIT_SECONDS = 900

IMPACT_RANK = {"BLOCKER": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
SEVERITY_RANK = {"BLOCKER": 0, "CRITICAL": 1, "MAJOR": 2, "MINOR": 3, "INFO": 4}

HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403

# Plain http only to a stand-in on this machine; anything else is https.
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}

TRIAGE_FIELDS = {"key", "rule", "file", "resolution", "reason"}
RESOLUTIONS = {"falsepositive": "false positive"}


class SonarError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class TriageFileError(Exception):
    pass


class RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """Fails a 3xx instead of following it, so the token in the header never reaches another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl} refused", headers, fp)


OPENER = urllib.request.build_opener(RefuseRedirect)


def host_refusal(host: str) -> str | None:
    """Why the host is refused, or None: https anywhere, http only on the loopback interface."""
    parts = urllib.parse.urlsplit(host)
    if parts.scheme == "https" and parts.hostname:
        return None
    if parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS:
        return None
    return f"SONAR_HOST_URL must be an https URL, or http on 127.0.0.1, ::1 or localhost: {host}"


def call(method: str, path: str, params: dict[str, str]) -> dict:
    """Sends one request; parameters go in the query of a GET and in the form body of a POST."""
    query = urllib.parse.urlencode(params)
    url, body = (f"{HOST}/{path}?{query}", None) if method == "GET" else (f"{HOST}/{path}", query.encode())
    headers = {"Authorization": f"Bearer {os.environ['SONAR_TOKEN']}", "Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with OPENER.open(request, timeout=60) as response:
            text = response.read()
            return json.loads(text) if text.strip() else {}
    except urllib.error.HTTPError as error:
        try:
            detail = "; ".join(e.get("msg", "") for e in json.load(error)["errors"])
        except (ValueError, KeyError, TypeError, AttributeError):
            detail = error.reason
        raise SonarError(f"{method} {path}: HTTP {error.code}: {detail}", error.code) from None
    except urllib.error.URLError as error:
        raise SonarError(f"{method} {path}: {error.reason}") from None


def get(path: str, params: dict[str, str]) -> dict:
    return call("GET", path, params)


def post(path: str, params: dict[str, str]) -> dict:
    return call("POST", path, params)


def explain(error: SonarError, permission: str) -> str:
    """The error, with what to do about a refused token or a missing permission."""
    if error.status == HTTP_UNAUTHORIZED:
        return f"SonarCloud refused the token ({error}): it is missing, expired or revoked."
    if error.status == HTTP_FORBIDDEN:
        return (
            f"The token lacks a permission ({error}): this needs '{permission}' on the project. "
            "Grant it to the token's user in SonarCloud, or do this step there."
        )
    return str(error)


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


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object's fields, refusing one that is given twice (json.load would keep the last silently)."""
    fields: dict[str, object] = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"the field {name!r} is given twice in one object")
        fields[name] = value
    return fields


def load_triage(path: str) -> list[dict[str, str]]:
    """Reads a triage file, refusing anything but the entries the module's docstring describes."""
    try:
        with open(path, encoding="utf-8") as file:
            entries = json.load(file, object_pairs_hook=unique_fields)
    except (OSError, ValueError) as error:
        raise TriageFileError(f"{path}: {error}") from None
    if not isinstance(entries, list):
        raise TriageFileError(f"{path}: expected a JSON list of entries")
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"{path}: entry {index}"
        if not isinstance(entry, dict) or set(entry) != TRIAGE_FIELDS:
            raise TriageFileError(f"{where}: expected exactly the fields {', '.join(sorted(TRIAGE_FIELDS))}")
        if not all(isinstance(value, str) and value.strip() for value in entry.values()):
            raise TriageFileError(f"{where}: every field is a non-empty string")
        padded = sorted(name for name, value in entry.items() if value != value.strip())
        if padded:
            raise TriageFileError(f"{where}: leading or trailing whitespace in {', '.join(padded)}")
        if entry["resolution"] not in RESOLUTIONS:
            raise TriageFileError(f"{where}: resolution is one of {', '.join(sorted(RESOLUTIONS))}")
        if len(entry["reason"].splitlines()) != 1:
            raise TriageFileError(f"{where}: the reason is one line")
        if entry["key"] in seen:
            raise TriageFileError(f"{where}: issue {entry['key']} is listed twice")
        seen.add(entry["key"])
    return entries


def triage(entries: list[dict[str, str]], scope: dict[str, str], prefix: str) -> tuple[set[str], int, list[str]]:
    """Marks each listed issue still open. Returns the keys marked, how many entries were not open, and the errors."""
    open_issues: dict[str, dict] = {}
    keys = [entry["key"] for entry in entries]
    try:
        for start in range(0, len(keys), KEYS_PER_SEARCH):
            batch = keys[start : start + KEYS_PER_SEARCH]
            data = get(
                "api/issues/search",
                {**scope, "issues": ",".join(batch), "resolved": "false", "ps": str(KEYS_PER_SEARCH)},
            )
            open_issues.update((issue["key"], issue) for issue in data["issues"])
    except SonarError as error:
        return set(), 0, [explain(error, "Browse")]

    marked: set[str] = set()
    errors: list[str] = []
    not_open = 0
    for entry in entries:
        issue = open_issues.get(entry["key"])
        if issue is None:
            not_open += 1
            continue
        file = issue["component"].removeprefix(prefix)
        if (issue["rule"], file) != (entry["rule"], entry["file"]):
            errors.append(
                f"Triage entry {entry['key']} names {entry['rule']} in {entry['file']}, but the open issue is "
                f"{issue['rule']} in {file}; correct the entry."
            )
            continue
        try:
            post("api/issues/do_transition", {"issue": entry["key"], "transition": entry["resolution"]})
        except SonarError as error:
            errors.append(explain(error, "Administer Issues"))
            if error.status in (HTTP_UNAUTHORIZED, HTTP_FORBIDDEN):
                break  # every later entry would be refused the same way
            continue
        marked.add(entry["key"])
        try:
            post("api/issues/add_comment", {"issue": entry["key"], "text": entry["reason"]})
        except SonarError as error:
            errors.append(
                f"Issue {entry['key']} is marked {RESOLUTIONS[entry['resolution']]}, but its reason was not added "
                f"({explain(error, 'Browse')}). A later run will not add it, as the issue is no longer open: add it "
                f"by hand to issue {entry['key']} in SonarCloud: {entry['reason']}"
            )
            if error.status in (HTTP_UNAUTHORIZED, HTTP_FORBIDDEN):
                break
    return marked, not_open, errors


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


def plural(count: int, word: str, words: str | None = None) -> str:
    return f"{count} {word if count == 1 else words or word + 's'}"


def triage_line(path: str, entries: list[dict[str, str]], marked: set[str], not_open: int, failed: bool) -> str:
    if not entries:
        return f"Triage from `{path}`: no entries."
    counts = {resolution: 0 for resolution in RESOLUTIONS}
    for entry in entries:
        if entry["key"] in marked:
            counts[entry["resolution"]] += 1
    parts = [f"marked {len(marked)}"]
    if marked:
        parts[0] += " (" + ", ".join(f"{n} {RESOLUTIONS[r]}" for r, n in counts.items() if n) + ")"
    parts.append(f"{plural(not_open, 'listed issue')} not open in this analysis")
    line = f"Triage from `{path}`: {plural(len(entries), 'entry', 'entries')}, " + "; ".join(parts)
    return line + (". **Some entries failed; see the run's errors.**" if failed else ".")


def table(found: list[dict], total: int, prefix: str, heading: list[str]) -> list[str]:
    """The heading, then a row per issue, most severe first, until the summary's size limit."""
    lines = list(heading)
    if not found:
        return lines
    lines += ["| Severity | Rule | File | Message |", "| --- | --- | --- | --- |"]
    size = sum(len(line.encode()) + 1 for line in lines)
    shown = 0
    for issue in sorted(found, key=rank):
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
    return lines


def write_summary(lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(text)
    else:
        sys.stdout.write(text)


def arguments() -> argparse.Namespace:
    # Python run with -OO drops docstrings, and the help then goes without its summary.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("project")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--branch")
    which.add_argument("--pull-request")
    parser.add_argument("--report-task")
    parser.add_argument("--triage")
    parser.add_argument("--language")
    return parser.parse_args()


def fail(message: str) -> int:
    print(f"::error::{message}", file=sys.stderr)
    return 1


def main() -> int:
    args = arguments()
    refusal = host_refusal(HOST)
    if refusal:
        return fail(refusal)
    if not os.environ.get("SONAR_TOKEN"):
        return fail("SONAR_TOKEN is empty: the SonarCloud token is not available to this run.")
    try:
        entries = load_triage(args.triage) if args.triage else []
    except TriageFileError as error:
        return fail(str(error))

    if args.branch:
        scope, label = {"branch": args.branch}, f"branch `{args.branch}`"
    else:
        scope, label = {"pullRequest": args.pull_request}, f"pull request #{args.pull_request}"
    link = f"{HOST}/project/issues?" + urllib.parse.urlencode({"id": args.project, **scope, "resolved": "false"})
    prefix = f"{args.project}:"
    project_scope = {"componentKeys": args.project, **scope}

    gate = ""
    if args.report_task:
        try:
            analysis = wait_for(args.report_task)
            verdict = get("api/qualitygates/project_status", {"analysisId": analysis})["projectStatus"]["status"]
        except SonarError as error:
            return fail(explain(error, "Browse"))
        gate = f"Quality gate: **{verdict}**. "

    marked: set[str] = set()
    errors: list[str] = []
    triaged: list[str] = []
    if args.triage:
        marked, not_open, errors = triage(entries, project_scope, prefix)
        for error in errors:
            print(f"::error::{error}", file=sys.stderr)
        triaged = [triage_line(args.triage, entries, marked, not_open, bool(errors)), ""]

    try:
        found, total = issues(project_scope)
    except SonarError as error:
        return fail(explain(error, "Browse"))
    # The search may still count an issue marked a moment ago.
    kept = [issue for issue in found if issue["key"] not in marked]
    total -= len(found) - len(kept)

    title = f"SonarCloud ({args.language})" if args.language else "SonarCloud"
    heading = [
        f"## {title}: {plural(total, 'open issue')} on {label}",
        "",
        f"{gate}[Open them in SonarCloud]({link}).",
        "",
        *triaged,
    ]
    write_summary(table(kept, total, prefix, heading))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
