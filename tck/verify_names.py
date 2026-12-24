#!/usr/bin/env python3
"""Checks that the five languages offer the same public names.

    python3 tck/verify_names.py

docs/guide/names.md is the source: its tables give the name of every concept in each language. The check reads the
sources and needs no build. It reports:

- a name in a table that the language does not have
- a name in a table that the language declares but does not export
- a public name of a language that is in no table and follows none of the conventions in OWN
- a type of a table whose fields are not the same in every language

A member of a type, such as a method or a nested type in Java, is only looked up as a word in the code of the language.

The exit code is 1 when it reports something.
"""

import ast
import io
import re
import sys
import tokenize
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TABLES = REPO / "docs" / "guide" / "names.md"
SOURCES = {
    "rust": "rust/src/**/*.rs",
    "ts": "ts/src/**/*.ts",
    "python": "python/src/**/*.py",
    "java": "java/src/main/java/**/*.java",
    "go": "go/*.go",
}

# The rows that name packages, not identifiers.
PACKAGE_ROWS = ("Package or module", "Import name")

# Public names that one language has by its own conventions, so that no table lists them.
OWN = {
    "rust": {
        r"DEFAULT_\w+": "a default value, a field of the default parameters",
        r"(Anthropic|Gemini|OpenAiChat|OpenAiResponses|SystemOne)Provider|ANTHROPIC_\w+": "a provider, its constants",
    },
    "ts": {
        r"ALL_\w+": "the values of a closed vocabulary, which is a string union",
        r"DEFAULT_\w+": "a default value, a field of the default parameters in Rust, Java and Go",
        r"parse[A-Z]\w*": "reads the JSON form, because a type has no methods",
        r"\w+ToJson": "writes the JSON form",
        r"is[A-Z]\w*": "a type guard",
        r"assertNever": "makes a switch exhaustive, which the other languages do by themselves",
        r"format\w+Error": "the message of an error, which is a plain object",
        r"(Anthropic|Gemini|OpenAiChat|OpenAiResponses|SystemOne)Provider|ANTHROPIC_\w+": "a provider, its constants",
    },
    "python": {
        r"\w+_(to|from)_dict": "the JSON form of a union, which has no class of its own",
        r"DEFAULT_\w+": "a default value, a field of the default parameters in Rust, Java and Go",
        r"\w+Detail": "a variant of an error, or the union of them",
        r"\w+(Block|Chunk)": "a variant of ContentBlock, StreamingChunk or SpeechChunk",
        r"(FinishReason|ResponseFormat|SafetyCategory|ToolChoice)[A-Z]\w*": "a variant of the union",
        r"(Anthropic|Gemini|OpenAiChat|OpenAiResponses|SystemOne)Provider|ANTHROPIC_\w+": "a provider, its constants",
    },
    "java": {},
    "go": {
        r"All[A-Z]\w*": "the values of a closed vocabulary",
        r"New[A-Z]\w*": "a constructor",
        r"Default[A-Z]\w*": "a default value",
        r"Unmarshal[A-Z]\w*": "reads the JSON form of an interface",
        r"\w+(Block|Chunk)": "a variant of ContentBlock, StreamingChunk or SpeechChunk",
        r"(FinishReason|ResponseFormat|SafetyCategory|ToolChoice)[A-Z]\w*": "a variant of the union",
        r"\w+ErrorKind|(AggErr|CoercionErr|ErrKind|ProfileErr|RouteErr)[A-Z]\w*": "the kinds of an error",
        r"(Anthropic|Gemini|OpenAIChat|OpenAIResponses|SystemOne)Provider": "a provider",
        r"Anthropic(Version|\w+Beta)": "a constant of the Anthropic wire",
    },
}


def snake(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def identifiers(cell: str) -> set[str]:
    """The names in the code of a cell, without a variable before a dot, a string argument and `with_*`."""
    code = re.sub(r"\b[a-z]\w*\.(?=\w)|(?<=\()\"\w*\"", "", "\n".join(re.findall(r"`([^`]*)`", cell)))
    return {name for name in re.findall(r"[A-Za-z_]\w*", code) if name.strip("_") == name}


def table_rows() -> list[dict[str, set[str]]]:
    """By language, the identifiers in each row of the tables."""
    rows = []
    for line in TABLES.read_text().splitlines():
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) == len(SOURCES) + 1 and cells[0] not in ("Concept", "---", *PACKAGE_ROWS):
            rows.append({language: identifiers(cell) for language, cell in zip(SOURCES, cells[1:], strict=True)})
    return rows


def read_sources(language: str) -> dict[Path, str]:
    files = sorted(REPO.glob(SOURCES[language]))
    return {file: file.read_text() for file in files if not file.name.endswith("_test.go")}


@cache
def without_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)


def words_in(language: str, text: str) -> set[str]:
    """The words of the code, without its comments."""
    if language == "python":
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        return {token.string for token in tokens if token.type == tokenize.NAME}
    return set(re.findall(r"[A-Za-z_]\w*", without_comments(text)))


def exported(language: str, sources: dict[Path, str]) -> set[str]:
    """The public names at the top level of the package."""
    if language == "python":
        module = ast.parse(sources[REPO / "python/src/descoped_llm_client/__init__.py"])
        for node in module.body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                return set(ast.literal_eval(node.value))
    if language == "ts":
        index = without_comments(sources[REPO / "ts/src/index.ts"])
        lists = re.findall(r"export (?:type )?\{([^}]*)\}", index)
        return {item.split()[-1] for names in lists for item in names.split(",") if item.strip()}
    if language == "rust":
        root = without_comments(sources[REPO / "rust/src/lib.rs"])
        uses = re.findall(r"pub use ([^;]+);", root)
        names = {re.split(r"::|\s", item.strip())[-1] for use in uses for item in re.split(r"[{},]", use)}
        # An item of a public module is public as well.
        for module in re.findall(r"^pub mod (\w+);", root, re.MULTILINE):
            for file, text in sources.items():
                if file.relative_to(REPO / "rust/src").parts[0] in (module, f"{module}.rs"):
                    items = r"^pub (?:async |const )?(?:fn|struct|enum|trait|const|static|type) (\w+)"
                    names |= set(re.findall(items, text, re.MULTILINE))
        return names - {""}
    if language == "java":
        module = next(text for file, text in sources.items() if file.name == "module-info.java")
        packages = {package.replace(".", "/") for package in re.findall(r"exports ([\w.]+);", module)}
        return {
            file.stem
            for file, text in sources.items()
            if any(str(file.parent).endswith("/" + package) for package in packages)
            and re.search(rf"^public .*\b{file.stem}\b", text, re.MULTILINE)
        }
    names, values = set(), set()
    for text in map(without_comments, sources.values()):
        # A value of a closed vocabulary is a constant of its type.
        values |= set(re.findall(r"^\t([A-Z]\w*)\s+[A-Z]\w*\s*= \"", text, re.MULTILINE))
        names |= set(re.findall(r"^(?:func|type|var|const) ([A-Z]\w*)", text, re.MULTILINE))
        for block in re.findall(r"^(?:const|var|type) \(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL):
            names |= set(re.findall(r"^\t([A-Z]\w*)", block, re.MULTILINE))
    return names - values


# How a language declares a name at the top level of a file, exported from the package or not.
DECLARED = {
    "rust": r"^pub (?:async |const )?(?:fn|struct|enum|trait|const|static|type) (\w+)",
    "ts": r"^export (?:abstract )?(?:async )?(?:function|class|interface|type|const) (\w+)",
    "python": r"^(?:async def|def|class) (\w+)|^([A-Z]\w+)\b[^=\n]*= ",
    "java": r"^public (?:\w+ )*(?:class|interface|record|enum) (\w+)",
    "go": r"^(?:func|type) ([A-Z]\w*)",
}


def declared(language: str, sources: dict[Path, str]) -> set[str]:
    code = "\n".join(sources.values())
    return {name for found in re.finditer(DECLARED[language], code, re.MULTILINE) for name in found.groups() if name}


def inside(text: str, start: int, brackets: str) -> str:
    """What stands between the first bracket after `start` and the one that closes it."""
    start = text.index(brackets[0], start)
    depth = 0
    for position in range(start, len(text)):
        depth += (text[position] == brackets[0]) - (text[position] == brackets[1])
        if depth == 0:
            return text[start + 1 : position]
    raise ValueError(f"no {brackets[1]} closes {text[start : start + 60]!r}")


def flat(text: str, brackets: str) -> str:
    """The text without anything inside the brackets."""
    pattern = "|".join(rf"\{a}[^\{a}\{b}]*\{b}" for a, b in zip(brackets[::2], brackets[1::2], strict=True))
    while (shorter := re.sub(pattern, "", text)) != text:
        text = shorter
    return text


# How a record type starts, the brackets around its fields, and one field.
RECORDS = {
    "rust": (r"^\s*pub struct {}\b[^;(]*?\{{", "{}", r"\bpub (?:r#)?(\w+)\s*:"),
    "ts": (r"^export interface {}\b[^{{]*\{{", "{}", r"^\s*(?:readonly )?(\w+)\??\s*:"),
    "java": (r"\brecord {}\s*\(", "()", r"(\w+)\s*(?:,|$)"),
    "go": (r"^type {} struct \{{", "{}", r"^\t([A-Z]\w*)[ ,]"),
}


def fields(language: str, name: str, sources: dict[Path, str]) -> set[str] | None:
    """The fields of a record type, all written alike; None when the name is not one."""
    for text in sources.values():
        if language == "python":
            found = re.search(rf"^class {name}\b[^\n]*:\n(.*?)(?=^\S|\Z)", text, re.MULTILINE | re.DOTALL)
            is_record = found and re.search(rf"^@dataclass[^\n]*\n(?:@[^\n]*\n)*class {name}\b", text, re.MULTILINE)
            body = found and re.findall(r"^    (\w+)\s*:", found[1], re.MULTILINE)
            if is_record:
                return {alike(field) for field in body if not field.startswith("_")}
            continue
        start, brackets, field = RECORDS[language]
        text = without_comments(text)
        if found := re.search(start.format(name), text, re.MULTILINE):
            body = inside(text, found.start(), brackets)
            body = flat(body, "<>()") if language == "java" else flat(body, "{}")
            return {alike(name) for name in re.findall(field, body.strip("\n"), re.MULTILINE)}
    return None


def alike(field: str) -> str:
    """A field name without the style of its language: TypeScript and Python name the unit of a time."""
    return re.sub(r"_(ms|seconds)$", "", snake(field)).replace("open_router", "openrouter")


def main() -> int:
    rows = table_rows()
    sources = {language: read_sources(language) for language in SOURCES}
    problems = []
    for language, texts in sources.items():
        listed = set().union(*(row[language] for row in rows))
        public = exported(language, texts)
        words = set().union(*(words_in(language, text) for text in texts.values()))
        problems += [f"{language}: `{name}` in the tables does not exist" for name in sorted(listed - words)]
        hidden = (listed & declared(language, texts)) - public
        problems += [f"{language}: `{name}` in the tables is not exported" for name in sorted(hidden)]
        problems += [
            f"{language}: `{name}` is public and in no table"
            for name in sorted(public - listed)
            if not any(re.fullmatch(pattern, name) for pattern in OWN[language])
        ]
    compared = 0
    types = {name for row in rows for name in row["rust"] if name[0].isupper()}
    for name in sorted(types):
        found = {}
        for row in rows:
            for language, names in row.items():
                if name in row["rust"] and language not in found:
                    same = sorted(other for other in names if snake(other) == snake(name))
                    if own := fields(language, same[0], sources[language]) if same else None:
                        # TypeScript tells the variants of a union apart by `kind`; there it is no field of its own.
                        found[language] = own - {"kind"} if "kind" in row["ts"] else own
        compared += len(found) > 1
        for field in sorted(set().union(*found.values())):
            if missing := [language for language, own in found.items() if field not in own]:
                problems.append(f"{name}: no field `{field}` in {', '.join(missing)}")
    print("\n".join(problems))
    print(f"{len(rows)} concepts, the fields of {compared} types, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
