#!/usr/bin/env python3
"""Validate descoped/llm-client spec schemas, TCK fixtures, and multi-language parity reports.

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
import sys
from typing import Any

VALID_PROVIDER_KINDS = {
    "openai",
    "openai_compatible",
    "gemini",
    "anthropic",
    "openrouter",
}
VALID_LANGUAGES = {"rust", "ts", "python", "java", "go"}
VALID_MODES = {"unary", "stream", "list_models", "embed", "transcribe", "generate_image", "generate_speech", "generate_speech_stream"}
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
    if val == 0.0:
        return "0"
    sign = "-" if math.copysign(1.0, val) < 0 else ""
    a = abs(val)
    # Exact up to 2^53; above it ES prints shortest round-trip digits padded with zeros (repr path).
    if a == math.trunc(a) and a <= 2**53:
        return f"{sign}{int(a)}"
    # Python's shortest-roundtrip repr matches ECMAScript Ryu for finite floats;
    # normalize exponent thresholds (1e-6 <= a < 1e21 uses fixed notation in ES/JCS).
    s = repr(a)
    if "e" in s or "E" in s:
        mant, exp_s = s.lower().split("e")
        exp = int(exp_s)
        digits = mant.replace(".", "")
        if -6 <= exp < 21:
            if exp >= 0:
                int_len = exp + 1
                if int_len >= len(digits):
                    return f"{sign}{digits}{'0' * (int_len - len(digits))}"
                return f"{sign}{digits[:int_len]}.{digits[int_len:]}"
            return f"{sign}0.{'0' * (-exp - 1)}{digits}"
        exp_sign = "+" if exp >= 0 else "-"
        return f"{sign}{mant}e{exp_sign}{abs(exp)}"
    return f"{sign}{s.removesuffix('.0')}"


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
        return "{" + ",".join(
            f"{json.dumps(k, ensure_ascii=False)}:{jcs_dumps(v)}" for k, v in items
        ) + "}"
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
        errors.append(f"{manifest_path}: schema error at {'/'.join(map(str, err.path))}: {err.message}")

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
        return errors + [f"{path}: scenarios must be a non-empty list"]
    for sc in scenarios:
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
                er = ex.get("expect_request")
                rs = ex.get("response")
                if not isinstance(er, dict) or not er.get("method") or not er.get("path"):
                    errors.append(f"{path} ({sid}) exchange[{idx}]: missing method/path")
                if not isinstance(rs, dict) or (
                    rs.get("break_connection") != "before_head"
                    and not isinstance(rs.get("status"), int)
                ):
                    errors.append(f"{path} ({sid}) exchange[{idx}]: missing integer status")
        expected = sc.get("expected")
        if not isinstance(expected, dict) or expected.get("outcome") not in VALID_OUTCOMES:
            errors.append(f"{path} ({sid}): invalid expected.outcome")
    return errors


def validate_cassette_digests(path: pathlib.Path, doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for case in doc.get("cases", []):
        cid = case.get("id", "<missing>")
        if "cassette" in case:
            # A replay case: every step expected to replay a response must hit a recorded digest.
            recorded = {e.get("request_digest") for e in case["cassette"].get("entries", [])}
            for i, step in enumerate(case.get("steps", [])):
                if "expected_response" not in step:
                    continue
                digest = hashlib.sha256(jcs_dumps(step["request"]).encode("utf-8")).hexdigest()
                if digest not in recorded:
                    errors.append(f"{path} ({cid}): step {i} request digest {digest} is not recorded")
            continue
        canonical = jcs_dumps(case["request"])
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if canonical != case.get("expected_canonical_json"):
            errors.append(
                f"{path} ({cid}): canonical JSON mismatch:\n"
                f"  expected: {case.get('expected_canonical_json')}\n"
                f"  got:      {canonical}"
            )
        if digest != case.get("expected_sha256_hex"):
            errors.append(
                f"{path} ({cid}): digest mismatch: expected {case.get('expected_sha256_hex')}, got {digest}"
            )
    return errors


def validate_tck(
    repo_root: pathlib.Path, manifest_path: pathlib.Path, require_jsonschema: bool
) -> tuple[set[str], bool, list[str]]:
    schemas_dir = repo_root / "spec" / "schemas"
    errors = validate_schemas(schemas_dir)
    try:
        manifest = load_json(manifest_path)
    except ValueError as exc:
        return set(), False, errors + [str(exc)]

    if manifest.get("spec_version") != "0.1":
        errors.append(f"{manifest_path}: spec_version must be '0.1'")

    tck_root = manifest_path.parent
    suites = manifest.get("suites")
    if not isinstance(suites, list) or not suites:
        return set(), False, errors + [f"{manifest_path}: suites must be non-empty"]

    all_ids: set[str] = set()
    listed_files: set[pathlib.Path] = set()
    wire_files: list[pathlib.Path] = []

    for suite in suites:
        rel = suite.get("file")
        layer = suite.get("layer")
        cases = suite.get("cases")
        if layer not in {"vectors", "wire"} or not isinstance(rel, str) or not isinstance(cases, list):
            errors.append(f"{manifest_path}: malformed suite entry {suite!r}")
            continue

        suite_file = (tck_root / rel).resolve()
        listed_files.add(suite_file)
        if not suite_file.is_file():
            errors.append(f"{manifest_path}: missing suite file {rel}")
            continue

        try:
            doc = load_json(suite_file)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        item_key = "cases" if layer == "vectors" else "scenarios"
        items = doc.get(item_key)
        if not isinstance(items, list):
            errors.append(f"{suite_file}: missing list '{item_key}'")
            continue

        if layer == "wire":
            wire_files.append(suite_file)
            errors.extend(validate_wire_suite(suite_file, doc))
        elif suite_file.name == "cassette-digest.json":
            errors.extend(validate_cassette_digests(suite_file, doc))
        elif suite_file.name == "sse-parser.json":
            for item in items:
                size = item.get("push_bytes", 1)
                if type(size) is not int or size < 1:
                    errors.append(f"{suite_file} ({item.get('id')}): push_bytes must be an integer >= 1")

        file_ids = [item.get("id") for item in items]
        if len(file_ids) != len(set(file_ids)):
            errors.append(f"{suite_file}: duplicate case IDs inside file")
        if file_ids != cases:
            errors.append(
                f"{manifest_path}: cases for '{suite.get('name')}' do not match {rel} "
                f"(manifest={len(cases)}, file={len(file_ids)})"
            )
        for cid in cases:
            if cid in all_ids:
                errors.append(f"{manifest_path}: duplicate global case ID '{cid}'")
            all_ids.add(cid)

    errors.extend(validate_not_applicable(manifest, all_ids))

    for folder in ("vectors", "wire"):
        for candidate in sorted((tck_root / folder).glob("*.json")):
            if candidate.resolve() not in listed_files:
                errors.append(f"{candidate}: not registered in {manifest_path.name}")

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
    for rp in report_paths:
        try:
            rep = load_json(rp)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        lang = rep.get("language")
        if lang not in VALID_LANGUAGES:
            errors.append(f"{rp}: invalid language {lang!r}")
            continue
        if rep.get("spec_version") != "0.1":
            errors.append(f"{rp}: spec_version must be '0.1'")
        passed = set(rep.get("passed", []))
        failed = rep.get("failed", [])
        not_applicable = set(rep.get("not_applicable", []))
        allowed = {
            entry["case"]
            for entry in manifest.get("not_applicable", [])
            if lang in entry["languages"]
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TCK fixtures and language parity reports.")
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
                load_json(args.manifest.resolve()), manifest_ids, [p.resolve() for p in args.reports]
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
