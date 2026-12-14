#!/usr/bin/env python3
"""Validate descoped/llm-client spec schemas, TCK fixtures, and multi-language parity reports.

Zero third-party dependencies (Python 3.11+ stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
VALID_MODES = {"unary", "stream"}
VALID_OUTCOMES = {"ok", "error"}


def load_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc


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
        if not isinstance(exchanges, list) or not exchanges:
            errors.append(f"{path} ({sid}): exchanges must be non-empty")
        else:
            for idx, ex in enumerate(exchanges):
                er = ex.get("expect_request")
                rs = ex.get("response")
                if not isinstance(er, dict) or not er.get("method") or not er.get("path"):
                    errors.append(f"{path} ({sid}) exchange[{idx}]: missing method/path")
                if not isinstance(rs, dict) or not isinstance(rs.get("status"), int):
                    errors.append(f"{path} ({sid}) exchange[{idx}]: missing integer status")
        expected = sc.get("expected")
        if not isinstance(expected, dict) or expected.get("outcome") not in VALID_OUTCOMES:
            errors.append(f"{path} ({sid}): invalid expected.outcome")
    return errors


def validate_cassette_digests(path: pathlib.Path, doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for case in doc.get("cases", []):
        cid = case.get("id", "<missing>")
        canonical = json.dumps(
            case["request"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if canonical != case.get("expected_canonical_json"):
            errors.append(f"{path} ({cid}): canonical JSON mismatch")
        if digest != case.get("expected_sha256_hex"):
            errors.append(
                f"{path} ({cid}): digest mismatch: expected {case.get('expected_sha256_hex')}, got {digest}"
            )
    return errors


def validate_tck(repo_root: pathlib.Path, manifest_path: pathlib.Path) -> tuple[set[str], list[str]]:
    errors = validate_schemas(repo_root / "spec" / "schemas")
    try:
        manifest = load_json(manifest_path)
    except ValueError as exc:
        return set(), errors + [str(exc)]

    if manifest.get("spec_version") != "0.1":
        errors.append(f"{manifest_path}: spec_version must be '0.1'")

    tck_root = manifest_path.parent
    suites = manifest.get("suites")
    if not isinstance(suites, list) or not suites:
        return set(), errors + [f"{manifest_path}: suites must be non-empty"]

    all_ids: set[str] = set()
    listed_files: set[pathlib.Path] = set()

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
            errors.extend(validate_wire_suite(suite_file, doc))
        elif suite_file.name == "cassette-digest.json":
            errors.extend(validate_cassette_digests(suite_file, doc))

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

    # Ensure no orphaned vector or wire files exist outside manifest.json.
    for folder in ("vectors", "wire"):
        for candidate in sorted((tck_root / folder).glob("*.json")):
            if candidate.resolve() not in listed_files:
                errors.append(f"{candidate}: not registered in {manifest_path.name}")

    return all_ids, errors


def validate_reports(manifest_ids: set[str], report_paths: list[pathlib.Path]) -> list[str]:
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
        skipped = rep.get("skipped", [])
        if failed:
            errors.append(f"{rp} ({lang}): {len(failed)} failed case(s): {failed[:5]}")
        if skipped:
            errors.append(f"{rp} ({lang}): {len(skipped)} skipped case(s): {skipped[:5]}")
        missing = sorted(manifest_ids - passed)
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
    parser.add_argument("--reports", type=pathlib.Path, nargs="*", default=[])
    args = parser.parse_args()

    manifest_ids, errors = validate_tck(args.repo_root.resolve(), args.manifest.resolve())
    if args.reports:
        errors.extend(validate_reports(manifest_ids, [p.resolve() for p in args.reports]))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    msg = f"TCK valid: {len(manifest_ids)} required cases verified"
    if args.reports:
        msg += f"; {len(args.reports)} language report(s) at 100% parity"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
