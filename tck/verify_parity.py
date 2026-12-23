#!/usr/bin/env python3
"""Validate descoped/llm-client spec schemas, TCK fixtures, and multi-language parity reports.

Every rule of the spec is held by a case, or by a unit test in every language, or `tck/rules.json`
says why it can have neither; every case is asked for by a rule.

Runs with Python 3.11+ stdlib only; when the optional `jsonschema` package is installed (or
required via `--require-jsonschema`, as in CI), also validates `tck/manifest.json` and every
`tck/wire/*.json` suite against the Draft 2020-12 schemas under `spec/schemas/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
from typing import Any, NamedTuple

VALID_PROVIDER_KINDS = {
    "openai",
    "openai_compatible",
    "gemini",
    "anthropic",
    "openrouter",
    "system_one",
}
VALID_LANGUAGES = {"rust", "ts", "python", "java", "go"}
VALID_MODES = {
    "unary",
    "stream",
    "list_models",
    "embed",
    "transcribe",
    "generate_image",
    "generate_speech",
    "generate_speech_stream",
    "decide",
}
VALID_OUTCOMES = {"ok", "error", "abandoned", "absent"}


def load_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc


def _jcs_number(val: int | float) -> str:
    """Serialize an IEEE 754 number per RFC 8785 §3.2.2.3 (ECMAScript Number::toString)."""
    if isinstance(val, int) and not isinstance(val, bool):
        if -9_007_199_254_740_991 <= val <= 9_007_199_254_740_991:
            return str(val)
        try:
            val = float(val)
        except OverflowError as exc:
            raise ValueError(f"integer too large for JCS: {val!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite number not allowed in JCS: {val!r}")
    # -0.0 < 0 is false, so -0 takes no sign and prints as 0 (RFC 8785, section 3.2.2.3).
    sign = "-" if val < 0 else ""
    a = abs(val)
    # Exact up to 2^53; above it ES prints shortest round-trip digits padded with zeros (repr path).
    if a == math.trunc(a) and a <= 2**53:
        return f"{sign}{int(a)}"
    # Python's shortest-roundtrip repr matches ECMAScript Ryu for finite floats.
    s = repr(a)
    if "e" in s or "E" in s:
        return sign + _es_from_exponent_repr(s)
    return f"{sign}{s.removesuffix('.0')}"


def _es_from_exponent_repr(s: str) -> str:
    """A positive repr in exponent form, written as ECMAScript Number::toString writes it: fixed
    notation for 1e-6 <= a < 1e21, else `<mantissa>e<sign><exponent>`."""
    mant, exp_s = s.lower().split("e")
    exp = int(exp_s)
    digits = mant.replace(".", "")
    if exp < -6 or exp >= 21:
        exp_sign = "+" if exp >= 0 else "-"
        return f"{mant}e{exp_sign}{abs(exp)}"
    if exp < 0:
        return f"0.{'0' * (-exp - 1)}{digits}"
    int_len = exp + 1
    if int_len >= len(digits):
        return f"{digits}{'0' * (int_len - len(digits))}"
    return f"{digits[:int_len]}.{digits[int_len:]}"


def jcs_dumps(value: Any) -> str:
    """RFC 8785 (JCS) canonical JSON serialization (UTF-16 key sort + ES numbers)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _jcs_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(jcs_dumps(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        return (
            "{"
            + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{jcs_dumps(v)}" for k, v in items)
            + "}"
        )
    raise TypeError(f"unsupported JCS value type: {type(value).__name__}")


def validate_schemas(schemas_dir: pathlib.Path) -> list[str]:
    errors: list[str] = []
    schema_files = sorted(schemas_dir.glob("*.schema.json"))
    if not schema_files:
        return [f"no *.schema.json files found in {schemas_dir}"]
    for sf in schema_files:
        try:
            doc = load_json(sf)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(doc, dict):
            errors.append(f"{sf}: root must be an object")
            continue
        if doc.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            errors.append(f"{sf}: $schema must be Draft 2020-12")
        if not isinstance(doc.get("$id"), str) or not doc["$id"].startswith("https://"):
            errors.append(f"{sf}: missing valid $id")
    return errors


def validate_with_jsonschema(
    schemas_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    wire_files: list[pathlib.Path],
    require: bool,
) -> tuple[bool, list[str]]:
    try:
        from jsonschema import Draft202012Validator
        from referencing import Registry, Resource
    except ImportError:
        if require:
            return False, [
                "jsonschema package is required (--require-jsonschema) but not installed"
            ]
        return False, []

    errors: list[str] = []
    resources: list[tuple[str, Resource[Any]]] = []
    schemas_by_name: dict[str, dict[str, Any]] = {}
    for sf in sorted(schemas_dir.glob("*.schema.json")):
        doc = load_json(sf)
        Draft202012Validator.check_schema(doc)
        schemas_by_name[sf.name] = doc
        resources.append((doc["$id"], Resource.from_contents(doc)))

    registry: Registry[Any] = Registry().with_resources(resources)

    manifest_validator = Draft202012Validator(
        schemas_by_name["tck-manifest.schema.json"], registry=registry
    )
    manifest_doc = load_json(manifest_path)
    for err in manifest_validator.iter_errors(manifest_doc):
        errors.append(
            f"{manifest_path}: schema error at {'/'.join(map(str, err.path))}: {err.message}"
        )

    rules_validator = Draft202012Validator(
        schemas_by_name["tck-rules.schema.json"], registry=registry
    )
    for err in rules_validator.iter_errors(load_json(manifest_path.parent / "rules.json")):
        errors.append(
            f"tck/rules.json: schema error at {'/'.join(map(str, err.path))}: {err.message}"
        )

    wire_validator = Draft202012Validator(
        schemas_by_name["tck-wire-scenario.schema.json"], registry=registry
    )
    for wf in wire_files:
        wire_doc = load_json(wf)
        for err in wire_validator.iter_errors(wire_doc):
            errors.append(f"{wf}: schema error at {'/'.join(map(str, err.path))}: {err.message}")

    return True, errors


def validate_wire_suite(path: pathlib.Path, doc: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return [f"{path}: root must be an object"]
    if doc.get("provider_kind") not in VALID_PROVIDER_KINDS:
        errors.append(f"{path}: invalid provider_kind {doc.get('provider_kind')!r}")
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return [*errors, f"{path}: scenarios must be a non-empty list"]
    for sc in scenarios:
        errors.extend(_validate_scenario(path, sc))
    return errors


def _validate_scenario(path: pathlib.Path, sc: dict[str, Any]) -> list[str]:
    """One wire scenario: its mode, its profile, its exchanges and its expected outcome."""
    errors: list[str] = []
    sid = sc.get("id", "<missing>")
    if sc.get("mode") not in VALID_MODES:
        errors.append(f"{path} ({sid}): invalid mode {sc.get('mode')!r}")
    prof = sc.get("profile")
    if not isinstance(prof, dict) or prof.get("kind") not in VALID_PROVIDER_KINDS:
        errors.append(f"{path} ({sid}): invalid profile")
    exchanges = sc.get("exchanges")
    if not isinstance(exchanges, list):
        errors.append(f"{path} ({sid}): exchanges must be a list (empty [] allowed for pre-flight)")
    else:
        for idx, ex in enumerate(exchanges):
            errors.extend(_validate_exchange(f"{path} ({sid}) exchange[{idx}]", ex))
    expected = sc.get("expected")
    if not isinstance(expected, dict) or expected.get("outcome") not in VALID_OUTCOMES:
        errors.append(f"{path} ({sid}): invalid expected.outcome")
    return errors


def _validate_exchange(where: str, ex: dict[str, Any]) -> list[str]:
    """One exchange: the request it expects names a method and a path, and its response has a
    status unless the connection breaks before the head."""
    errors: list[str] = []
    er = ex.get("expect_request")
    rs = ex.get("response")
    if not isinstance(er, dict) or not er.get("method") or not er.get("path"):
        errors.append(f"{where}: missing method/path")
    if not isinstance(rs, dict) or (
        rs.get("break_connection") != "before_head" and not isinstance(rs.get("status"), int)
    ):
        errors.append(f"{where}: missing integer status")
    return errors


def validate_cassette_digests(path: pathlib.Path, doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for case in doc.get("cases", []):
        cid = case.get("id", "<missing>")
        if "cassette" in case:
            errors.extend(_validate_replay_case(f"{path} ({cid})", case))
        else:
            errors.extend(_validate_digest_case(f"{path} ({cid})", case))
    return errors


def _validate_replay_case(where: str, case: dict[str, Any]) -> list[str]:
    """A replay case: every step expected to replay a response must hit a recorded digest."""
    if case.get("expected_refused"):
        return []
    recorded = {e.get("request_digest") for e in case["cassette"].get("entries", [])}
    errors: list[str] = []
    for i, step in enumerate(case.get("steps", [])):
        if "expected_response" not in step:
            continue
        digest = hashlib.sha256(jcs_dumps(step["request"]).encode("utf-8")).hexdigest()
        if digest not in recorded:
            errors.append(f"{where}: step {i} request digest {digest} is not recorded")
    return errors


def _validate_digest_case(where: str, case: dict[str, Any]) -> list[str]:
    """A digest case: the request's canonical JSON and its SHA-256 are the ones the case names."""
    errors: list[str] = []
    canonical = jcs_dumps(case["request"])
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if canonical != case.get("expected_canonical_json"):
        errors.append(
            f"{where}: canonical JSON mismatch:\n"
            f"  expected: {case.get('expected_canonical_json')}\n"
            f"  got:      {canonical}"
        )
    if digest != case.get("expected_sha256_hex"):
        errors.append(
            f"{where}: digest mismatch: expected {case.get('expected_sha256_hex')}, got {digest}"
        )
    return errors


class _SuiteCheck(NamedTuple):
    """What one suite entry of the manifest gives the whole check."""

    #: The suite's file, resolved; None when the entry is malformed.
    file: pathlib.Path | None
    #: The case IDs the entry registers; empty unless its file was read.
    cases: list[str]
    #: Whether the file is a wire suite that was read, for the schema pass.
    wire: bool
    errors: list[str]


def _check_suite(
    tck_root: pathlib.Path, manifest_path: pathlib.Path, suite: dict[str, Any]
) -> _SuiteCheck:
    """One suite entry: its file exists and is read, its contents pass the checks of its kind, and
    its case IDs are the ones the manifest lists, each once."""
    rel = suite.get("file")
    layer = suite.get("layer")
    cases = suite.get("cases")
    if layer not in {"vectors", "wire"} or not isinstance(rel, str) or not isinstance(cases, list):
        return _SuiteCheck(None, [], False, [f"{manifest_path}: malformed suite entry {suite!r}"])

    suite_file = (tck_root / rel).resolve()
    if not suite_file.is_file():
        return _SuiteCheck(suite_file, [], False, [f"{manifest_path}: missing suite file {rel}"])
    try:
        doc = load_json(suite_file)
    except ValueError as exc:
        return _SuiteCheck(suite_file, [], False, [str(exc)])

    item_key = "cases" if layer == "vectors" else "scenarios"
    items = doc.get(item_key)
    if not isinstance(items, list):
        return _SuiteCheck(suite_file, [], False, [f"{suite_file}: missing list '{item_key}'"])

    errors = _validate_suite_items(suite_file, layer, doc, items)
    file_ids = [item.get("id") for item in items]
    if len(file_ids) != len(set(file_ids)):
        errors.append(f"{suite_file}: duplicate case IDs inside file")
    if file_ids != cases:
        errors.append(
            f"{manifest_path}: cases for '{suite.get('name')}' do not match {rel} "
            f"(manifest={len(cases)}, file={len(file_ids)})"
        )
    return _SuiteCheck(suite_file, cases, layer == "wire", errors)


def _validate_suite_items(
    suite_file: pathlib.Path, layer: str, doc: Any, items: list[Any]
) -> list[str]:
    """The checks of a suite's own kind: a wire suite's scenarios, the cassette digests, and the
    SSE parser's push sizes."""
    if layer == "wire":
        return validate_wire_suite(suite_file, doc)
    if suite_file.name == "cassette-digest.json":
        return validate_cassette_digests(suite_file, doc)
    if suite_file.name == "sse-parser.json":
        errors: list[str] = []
        for item in items:
            size = item.get("push_bytes", 1)
            if type(size) is not int or size < 1:
                errors.append(
                    f"{suite_file} ({item.get('id')}): push_bytes must be an integer >= 1"
                )
        return errors
    return []


def _unregistered_suites(
    tck_root: pathlib.Path, manifest_path: pathlib.Path, listed_files: set[pathlib.Path]
) -> list[str]:
    """Every suite file under tck/vectors and tck/wire is listed in the manifest."""
    return [
        f"{candidate}: not registered in {manifest_path.name}"
        for folder in ("vectors", "wire")
        for candidate in sorted((tck_root / folder).glob("*.json"))
        if candidate.resolve() not in listed_files
    ]


def validate_tck(
    repo_root: pathlib.Path, manifest_path: pathlib.Path, require_jsonschema: bool
) -> tuple[set[str], bool, list[str]]:
    schemas_dir = repo_root / "spec" / "schemas"
    errors = validate_schemas(schemas_dir)
    try:
        manifest = load_json(manifest_path)
    except ValueError as exc:
        return set(), False, [*errors, str(exc)]

    if manifest.get("spec_version") != "0.3":
        errors.append(f"{manifest_path}: spec_version must be '0.3'")

    tck_root = manifest_path.parent
    suites = manifest.get("suites")
    if not isinstance(suites, list) or not suites:
        return set(), False, [*errors, f"{manifest_path}: suites must be non-empty"]

    all_ids: set[str] = set()
    listed_files: set[pathlib.Path] = set()
    wire_files: list[pathlib.Path] = []

    for suite in suites:
        check = _check_suite(tck_root, manifest_path, suite)
        errors.extend(check.errors)
        if check.file is None:
            continue
        listed_files.add(check.file)
        if check.wire:
            wire_files.append(check.file)
        for cid in check.cases:
            if cid in all_ids:
                errors.append(f"{manifest_path}: duplicate global case ID '{cid}'")
            all_ids.add(cid)

    errors.extend(validate_not_applicable(manifest, all_ids))
    errors.extend(validate_rules(repo_root, all_ids))
    errors.extend(_unregistered_suites(tck_root, manifest_path, listed_files))

    used_jsonschema, schema_errors = validate_with_jsonschema(
        schemas_dir, manifest_path, wire_files, require_jsonschema
    )
    errors.extend(schema_errors)

    return all_ids, used_jsonschema, errors


def validate_not_applicable(manifest: dict[str, Any], manifest_ids: set[str]) -> list[str]:
    """Every entry names a required case once, and at least one language still runs it."""
    errors: list[str] = []
    seen: set[str] = set()
    entries = manifest.get("not_applicable")
    if not isinstance(entries, list):
        return ["not_applicable must be a list"]
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"case", "languages", "reason"}:
            errors.append(f"not_applicable: an entry has a case, languages and a reason: {entry}")
            continue
        cid = entry["case"]
        if cid not in manifest_ids:
            errors.append(f"not_applicable: '{cid}' is not a required case")
        if cid in seen:
            errors.append(f"not_applicable: '{cid}' is listed twice")
        seen.add(cid)
        unknown = sorted(set(entry["languages"]) - VALID_LANGUAGES)
        if unknown:
            errors.append(f"not_applicable: '{cid}' names unknown language(s) {unknown}")
        if set(entry["languages"]) >= VALID_LANGUAGES:
            errors.append(f"not_applicable: no language runs '{cid}'")
        if not entry["reason"].strip():
            errors.append(f"not_applicable: '{cid}' needs a reason")
    return errors


def validate_reports(
    manifest: dict[str, Any], manifest_ids: set[str], report_paths: list[pathlib.Path]
) -> list[str]:
    errors: list[str] = []
    seen: dict[str, pathlib.Path] = {}
    for rp in report_paths:
        try:
            rep = load_json(rp)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(rep, dict):
            errors.append(f"{rp}: a report is a JSON object")
            continue
        lang = str(rep.get("language"))
        if rp.name != f"tck-report-{lang}.json":
            errors.append(f"{rp}: a report of {lang!r} must be named tck-report-{lang}.json")
        if lang in seen:
            errors.append(f"{rp}: {seen[lang]} is a report of {lang!r} too")
        seen[lang] = rp
        errors.extend(_validate_report(manifest, manifest_ids, rp, rep))
    return errors


def _validate_report(
    manifest: dict[str, Any], manifest_ids: set[str], rp: pathlib.Path, rep: dict[str, Any]
) -> list[str]:
    """One language's report: no case failed, every required case passed unless the manifest
    marks it not applicable to that language, and no case is unknown."""
    lang = rep.get("language")
    if lang not in VALID_LANGUAGES:
        return [f"{rp}: invalid language {lang!r}"]
    errors: list[str] = []
    if rep.get("spec_version") != "0.3":
        errors.append(f"{rp}: spec_version must be '0.3'")
    passed = set(rep.get("passed", []))
    failed = rep.get("failed", [])
    not_applicable = set(rep.get("not_applicable", []))
    allowed = {
        entry["case"] for entry in manifest.get("not_applicable", []) if lang in entry["languages"]
    }
    if failed:
        errors.append(f"{rp} ({lang}): {len(failed)} failed case(s): {failed[:5]}")
    if not_applicable != allowed:
        errors.append(
            f"{rp} ({lang}): not_applicable differs from the manifest:"
            f" {sorted(not_applicable ^ allowed)[:5]}"
        )
    if both := sorted(passed & not_applicable):
        errors.append(f"{rp} ({lang}): both passed and not applicable: {both[:5]}")
    missing = sorted(manifest_ids - passed - allowed)
    extra = sorted(passed - manifest_ids)
    if missing:
        errors.append(f"{rp} ({lang}): {len(missing)} missing case(s): {missing[:5]}")
    if extra:
        errors.append(f"{rp} ({lang}): {len(extra)} unknown case(s): {extra[:5]}")
    return errors


class Block(NamedTuple):
    """A paragraph line, list item, table row or code block of the spec."""

    line: int
    section: str
    text: str

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.strip().encode()).hexdigest()[:12]


def spec_blocks(spec: str) -> list[Block]:
    """The text of the spec in blocks, without headings, rulers and the line under a table's head.

    Raises ValueError for a code block that never ends, which would hide the rest of the text.
    """
    blocks: list[Block] = []
    section = ""
    fence: list[str] | None = None
    start = 0
    for number, line in enumerate(spec.split("\n"), 1):
        text = line.strip()
        if text.startswith("```"):
            if fence is None:
                fence, start = [], number
            else:
                blocks.append(Block(start, section, "\n".join(fence)))
                fence = None
        elif fence is not None:
            fence.append(line)
        elif line.startswith("#"):
            heading = re.match(r"#+ +(\d[\d.]*)", line)
            section = heading[1].rstrip(".") if heading else section
        elif text and text != "---" and not re.fullmatch(r"\|[-| :]+\|", text):
            blocks.append(Block(number, section, line))
    if fence is not None:
        raise ValueError(f"the spec's code block that starts on line {start} never ends")
    return blocks


def validate_rules(repo_root: pathlib.Path, manifest_ids: set[str]) -> list[str]:
    """`tck/rules.json` maps each block of the spec to its rules, and a rule to what holds it."""
    path = repo_root / "tck" / "rules.json"
    try:
        doc = load_json(path)
        spec = (repo_root / doc["spec"]).read_text(encoding="utf-8")
        return _check_rules(repo_root, doc, spec_blocks(spec), manifest_ids)
    except (ValueError, OSError) as exc:
        return [f"tck/rules.json: {exc}"]
    except (KeyError, TypeError, AttributeError) as exc:
        return [f"tck/rules.json: not as tck-rules.schema.json says: {exc!r}"]


def _check_rules(
    repo_root: pathlib.Path, doc: dict[str, Any], blocks: list[Block], manifest_ids: set[str]
) -> list[str]:
    errors: list[str] = []
    entries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in doc["blocks"]:
        entries.setdefault((entry["section"], entry["digest"]), []).append(entry)
    cases: set[str] = set()
    groups: set[str] = set()
    for block in blocks:
        found = entries.get((block.section, block.digest))
        if not found:
            errors.append(
                f"{doc['spec']}:{block.line}: new or changed text in §{block.section}; give each "
                f"of its rules a case in tck/rules.json, under the digest {block.digest}"
            )
            continue
        entry = found.pop()
        for rule in entry.get("rules", []):
            errors.extend(_check_rule(block, rule, manifest_ids, set(doc["tests"])))
            cases.update(rule.get("cases", []))
            groups.update(rule.get("tests", []))
    for (section, digest), left in entries.items():
        errors.extend(
            f"tck/rules.json: §{section} of the spec has no text {digest} ({entry['text']!r})"
            for entry in left
        )
    errors.extend(
        f"tck/rules.json: no rule asks for the case '{cid}'" for cid in sorted(manifest_ids - cases)
    )
    errors.extend(
        f"tck/rules.json: no rule names the tests '{name}'"
        for name in sorted(set(doc["tests"]) - groups)
    )
    for name, group in doc["tests"].items():
        errors.extend(_check_tests(repo_root, name, group))
    return errors


def _check_rule(
    block: Block, rule: dict[str, Any], manifest_ids: set[str], groups: set[str]
) -> list[str]:
    where = f"tck/rules.json: §{block.section}, {rule.get('rule')!r}"
    errors = []
    if not rule.get("rule") or rule["rule"] not in block.text:
        errors.append(f"{where}: is not in the text of its block")
    if unknown := set(rule) - {"rule", "cases", "tests", "reason"}:
        errors.append(f"{where}: unknown keys {sorted(unknown)}")
    if not (rule.get("cases") or rule.get("tests") or str(rule.get("reason", "")).strip()):
        errors.append(f"{where}: needs cases, tests, or the reason why it can have neither")
    errors.extend(
        f"{where}: '{cid}' is not in the manifest"
        for cid in rule.get("cases", [])
        if cid not in manifest_ids
    )
    errors.extend(
        f"{where}: there are no tests '{name}'"
        for name in rule.get("tests", [])
        if name not in groups
    )
    return errors


# How a test is written down in each language, not in a comment; TypeScript names it by its title.
TEST_DEFINITIONS = {
    "rust": r"^(?!\s*//).*\bfn {}\s*\(",
    "ts": r"^(?!\s*//).*\(\s*([\"'`]){}\1\s*,",
    "python": r"^(?!\s*#).*\bdef {}\s*\(",
    "java": r"^(?!\s*//).*\bvoid {}\s*\(",
    "go": r"^(?!\s*//).*\bfunc {}\s*\(",
}


def _check_tests(repo_root: pathlib.Path, name: str, group: dict[str, Any]) -> list[str]:
    """Each test is where the map says, and every language has one unless the map says why not."""
    where = f"tck/rules.json: tests '{name}'"
    errors = []
    languages = set()
    for test in group["in"]:
        file, _, title = test.partition("::")
        language = file.split("/")[0]
        if language not in VALID_LANGUAGES:
            errors.append(f"{where}: {test} is in no language's folder")
            continue
        languages.add(language)
        path = repo_root / file
        definition = TEST_DEFINITIONS[language].format(re.escape(title))
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        if not re.search(definition, text, re.MULTILINE):
            errors.append(f"{where}: {test} is not there")
    missing = VALID_LANGUAGES - languages
    if missing and not str(group.get("why", "")).strip():
        errors.append(f"{where}: none in {sorted(missing)}, and no 'why'")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate TCK fixtures and language parity reports."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=pathlib.Path("tck/manifest.json"))
    parser.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--require-jsonschema", action="store_true")
    parser.add_argument("--reports", type=pathlib.Path, nargs="*", default=[])
    args = parser.parse_args()

    manifest_ids, used_jsonschema, errors = validate_tck(
        args.repo_root.resolve(), args.manifest.resolve(), args.require_jsonschema
    )
    if args.reports and not errors:
        errors.extend(
            validate_reports(
                load_json(args.manifest.resolve()),
                manifest_ids,
                [p.resolve() for p in args.reports],
            )
        )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    schema_note = " (Draft 2020-12 jsonschema validated)" if used_jsonschema else ""
    msg = f"TCK valid: {len(manifest_ids)} required cases verified{schema_note}"
    if args.reports:
        msg += f"; {len(args.reports)} language report(s) at 100% parity"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
