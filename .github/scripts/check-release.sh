#!/usr/bin/env bash
# Checks a release before anything is published (RELEASING.md): every package of the repository carries the version,
# and the version's CHANGELOG.md section says which packages the release publishes, on a line such as
#
#   Published: Go, Python
#
# The five packages share one version and one tag v<version>; a release publishes only the packages it changes, and
# the others skip that version on their registry. Prints the published packages, one per line, so a publish workflow
# can refuse a package the release does not publish.
#
#   .github/scripts/check-release.sh 0.1.1          # before release:prepare: java/pom.xml may still be 0.1.1-SNAPSHOT
#   .github/scripts/check-release.sh 0.1.1 Go       # also fails unless the release publishes Go
set -euo pipefail -o noglob
cd "$(dirname "$0")/../.."

version="${1:?usage: check-release.sh <version> [package]}"
package="${2:-}"
packages="Rust TypeScript Python Java Go"
failed=false

fail() {
  echo "::error::$1" >&2
  failed=true
}

# Whether the space-separated list $1 holds the word $2 (plain strings: macOS ships bash 3.2).
has() {
  [[ " $1 " == *" $2 "* ]]
}

if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  fail "version must be like 0.1.0, was '$version'"
  exit 1
fi

# The version of a [[package]] in a Cargo.lock or uv.lock.
locked() {
  awk -v name="$2" '
    /^\[\[package\]\]/ { here = 0 }
    $0 == "name = \"" name "\"" { here = 1 }
    here && /^version = / { gsub(/"/, "", $3); print $3; exit }
  ' "$1"
}

check() {
  local file="$1" found="$2"
  [[ "$found" = "$version" ]] || fail "$file is at '$found', expected $version"
}

check rust/Cargo.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' rust/Cargo.toml | head -n 1)"
check rust/Cargo.lock "$(locked rust/Cargo.lock descoped-llm-client)"
check ts/package.json "$(node -p 'JSON.parse(require("node:fs").readFileSync("ts/package.json", "utf8")).version')"
check python/pyproject.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' python/pyproject.toml | head -n 1)"
check python/uv.lock "$(locked python/uv.lock descoped-llm-client)"
# release:prepare sets the release version on the tagged commit; before it, main holds <version>-SNAPSHOT.
pom="$(awk '
  /<parent>/ { p = 1 } /<\/parent>/ { p = 0; next }
  !p && /<version>/ { gsub(/.*<version>|<\/version>.*/, ""); print; exit }
' java/pom.xml)"
[[ "$pom" = "$version" || "$pom" = "$version-SNAPSHOT" ]] ||
  fail "java/pom.xml is at '$pom', expected $version or $version-SNAPSHOT"

section="$(awk -v v="$version" '
  $0 ~ "^## " { if (found) exit; if ($2 == v) { found = 1; next } }
  found { print }
' CHANGELOG.md)"
if ! command grep -q '[^[:space:]]' <<< "$section"; then
  fail "CHANGELOG.md has no section '## $version'"
  exit 1
fi
line="$(command grep '^Published: ' <<< "$section" || true)"
if [[ -z "$line" ]]; then
  fail "CHANGELOG.md section '## $version' has no line 'Published: <packages>' (of: $packages)"
  exit 1
fi
if [[ "$line" == *$'\n'* ]]; then
  fail "CHANGELOG.md section '## $version' has more than one 'Published:' line"
  exit 1
fi

published=""
for name in $(tr ',' ' ' <<< "${line#Published: }"); do
  if ! has "$packages" "$name"; then
    fail "CHANGELOG.md '## $version' publishes '$name', which is not a package ($packages)"
  elif has "$published" "$name"; then
    fail "CHANGELOG.md '## $version' names $name twice"
  else
    published="${published:+$published }$name"
  fi
done
[[ -n "$published" ]] || fail "CHANGELOG.md '## $version' publishes no package"

if [[ -n "$package" ]] && ! has "$published" "$package"; then
  fail "$version does not publish $package (Published: $published): nothing to do"
fi

[[ "$failed" = false ]] || exit 1
tr ' ' '\n' <<< "$published"
