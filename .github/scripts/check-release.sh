#!/usr/bin/env bash
# Checks a release before anything is published (RELEASING.md): every package of the repository carries the version,
# every OpenTelemetry package takes the clients of that minor version and no others, and the version's CHANGELOG.md
# section says which packages the release publishes, on a line such as
#
#   Published: Go, Python, Go OpenTelemetry
#
# The ten packages (five clients, five OpenTelemetry packages in otel/) share one version and one tag v<version>; a
# release publishes only the packages it changes, and the others skip that version on their registry. Prints the
# published packages, one per line, so a publish workflow can refuse a package the release does not publish.
#
#   .github/scripts/check-release.sh 0.1.1                       # before the tag: the POMs may still be 0.1.1-SNAPSHOT
#   .github/scripts/check-release.sh 0.1.1 Go                    # also fails unless the release publishes Go
#   .github/scripts/check-release.sh 0.1.1 "Go OpenTelemetry"    # the same for the Go OpenTelemetry package
set -euo pipefail -o noglob
cd "$(dirname "$0")/../.."

version="${1:?usage: check-release.sh <version> [package]}"
package="${2:-}"
# One name per line: an OpenTelemetry package is named by its language and "OpenTelemetry".
packages="Rust
TypeScript
Python
Java
Go
Rust OpenTelemetry
TypeScript OpenTelemetry
Python OpenTelemetry
Java OpenTelemetry
Go OpenTelemetry"
# The lowest client the OpenTelemetry packages take. An OpenTelemetry package works with the clients of its own minor
# version (from 1.0 on, major version), so this moves to the released version with every such release. It also moves
# when a patch release's observers need something its clients did not have before. Since 0.5.0 they read
# cache_write_tokens.
client_floor=0.5.0
failed=false

fail() {
  echo "::error::$1" >&2
  failed=true
}

# Whether the list $1, one name per line, holds the name $2.
has() {
  command grep -qxF -- "$2" <<< "$1"
}

# The packages, comma-separated, for a message.
listed() {
  paste -sd, - <<< "$1" | sed 's/,/, /g'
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

# The version of a project's own <version> in a pom.xml, outside <parent>.
pom_version() {
  awk '
    /<parent>/ { p = 1 } /<\/parent>/ { p = 0; next }
    !p && /<version>/ { gsub(/.*<version>|<\/version>.*/, ""); print; exit }
  ' "$1"
}

json() {
  node -p "JSON.parse(require('node:fs').readFileSync('$1', 'utf8'))$2"
}

check rust/Cargo.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' rust/Cargo.toml | head -n 1)"
check rust/Cargo.lock "$(locked rust/Cargo.lock descoped-llm-client)"
check ts/package.json "$(json ts/package.json .version)"
check python/pyproject.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' python/pyproject.toml | head -n 1)"
check python/uv.lock "$(locked python/uv.lock descoped-llm-client)"
# The tagged commit has the release version in both; before it, main holds <version>-SNAPSHOT.
tagged="$(git rev-parse -q --verify "refs/tags/v$version^{commit}" || true)"
for file in java/pom.xml otel/java/pom.xml; do
  pom="$(pom_version "$file")"
  if [[ "$tagged" = "$(git rev-parse HEAD)" ]]; then
    [[ "$pom" = "$version" ]] || fail "$file is at '$pom' in the tag v$version, expected $version"
  else
    [[ "$pom" = "$version" || "$pom" = "$version-SNAPSHOT" ]] ||
      fail "$file is at '$pom', expected $version or $version-SNAPSHOT"
  fi
done

# The OpenTelemetry packages carry the version like the clients. The Go module is versioned by its tag.
check otel/rust/Cargo.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' otel/rust/Cargo.toml | head -n 1)"
check otel/rust/Cargo.lock "$(locked otel/rust/Cargo.lock descoped-llm-client-otel)"
check otel/ts/package.json "$(json otel/ts/package.json .version)"
check otel/python/pyproject.toml "$(sed -n 's/^version = "\([^"]*\)"/\1/p' otel/python/pyproject.toml | head -n 1)"
check otel/python/uv.lock "$(locked otel/python/uv.lock descoped-llm-client-otel)"
# The Go module has no manifest version, but it reports one as its instrumentation scope.
check otel/go/observer.go "$(sed -n 's/^[[:space:]]*Version = "\([^"]*\)"/\1/p' otel/go/observer.go)"

# The Rust lock file also holds the client itself, which a publish with --locked refuses at another version.
check otel/rust/Cargo.lock "$(locked otel/rust/Cargo.lock descoped-llm-client)"

# The clients each OpenTelemetry package takes, as the registries read it: from the lowest one to the end of its minor
# version (from 1.0 on, major version). Another client can lose the telemetry of every call without a sign, because the
# client contains what an observer throws.
takes() {
  local file="$1" found="$2" expected="$3"
  [[ "$found" = "$expected" ]] || fail "$file takes the client '$found', expected '$expected'"
}
# The minor (from 1.0 on, major) version of a version, and the one after it.
line_of() {
  local major minor
  IFS=. read -r major minor _ <<< "$1"
  if [[ "$major" = 0 ]]; then echo "0.$minor"; else echo "$major"; fi
}
next_line() {
  local major minor
  IFS=. read -r major minor _ <<< "$1"
  if [[ "$major" = 0 ]]; then echo "0.$((minor + 1))"; else echo "$((major + 1))"; fi
}
[[ "$(line_of "$client_floor")" = "$(line_of "$version")" ]] ||
  fail "the OpenTelemetry packages take the client from $client_floor on, not the clients of $(line_of "$version"): \
move client_floor and their manifests to $version"
# Cargo and npm read a version of 0.x, with a caret in npm, as that minor version only, and from 1.0 on as the major
# version. Maven and Go have no upper limit that holds: a Maven range replaces the client the application asked for. The
# Java observer checks its client when it is made, and with Go a client that does not fit does not compile.
takes otel/rust/Cargo.toml \
  "$(sed -n 's/^descoped-llm-client = { version = "\([^"]*\)".*/\1/p' otel/rust/Cargo.toml)" "$client_floor"
takes otel/ts/package.json "$(json otel/ts/package.json ".peerDependencies['@descoped/llm-client']")" "^$client_floor"
takes otel/python/pyproject.toml \
  "$(sed -n 's/^ *"descoped-llm-client\([^"]*\)",*$/\1/p' otel/python/pyproject.toml)" \
  ">=$client_floor,<$(next_line "$client_floor")"
takes otel/java/pom.xml \
  "$(sed -n 's/.*<llm-client.version>\(.*\)<\/llm-client.version>.*/\1/p' otel/java/pom.xml)" "$client_floor"
takes otel/go/go.mod \
  "$(awk '$1 == "github.com/descoped/llm-client/go" && $2 ~ /^v/ { print $2; exit }' otel/go/go.mod)" "v$client_floor"
# The observers work with the lowest client. The five read the same fields and name the same operations, so Go's stands
# for all: it is compiled with the client of that tag, laid out as in the repository, where the go.mod replaces the
# client by ../../go. A floor that is the release itself has no tag yet and is the client beside the packages, which CI
# tests them with.
if [[ "$client_floor" != "$version" ]]; then
  if ! git rev-parse -q --verify "refs/tags/v$client_floor^{commit}" > /dev/null; then
    fail "the tag v$client_floor is not in this clone: fetch the tags"
  else
    lowest="$(mktemp -d)"
    trap 'rm -rf "$lowest"' EXIT
    git archive "v$client_floor" go | tar -x -C "$lowest"
    mkdir "$lowest/otel"
    cp -R otel/go "$lowest/otel/go"
    GOFLAGS=-mod=mod GOTOOLCHAIN=auto go -C "$lowest/otel/go" build ./... >&2 ||
      fail "the OpenTelemetry observers do not compile with the client $client_floor (above). Raise client_floor"
  fi
fi
# A package never requires a client newer than the release that publishes it.
IFS=. read -r -a have <<< "$version"
IFS=. read -r -a need <<< "$client_floor"
for i in 0 1 2; do
  (( 10#${have[i]} == 10#${need[i]} )) && continue
  (( 10#${have[i]} > 10#${need[i]} )) || fail "the OpenTelemetry packages require the client at $client_floor, above $version"
  break
done

# The CHANGELOG.md section of a version, without its heading.
section_of() {
  awk -v v="$1" '
    $0 ~ "^## " { if (found) exit; if ($2 == v) { found = 1; next } }
    found { print }
  ' CHANGELOG.md
}
# The packages a version's section names, one per line; none when it has no such line.
published_by() {
  section_of "$1" | sed -n 's/^Published: //p' | tr ',' '\n' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'
}
section="$(section_of "$version")"
if ! command grep -q '[^[:space:]]' <<< "$section"; then
  fail "CHANGELOG.md has no section '## $version'"
  exit 1
fi
line="$(command grep '^Published: ' <<< "$section" || true)"
if [[ -z "$line" ]]; then
  fail "CHANGELOG.md section '## $version' has no line 'Published: <packages>' (of: $(listed "$packages"))"
  exit 1
fi
if [[ "$line" == *$'\n'* ]]; then
  fail "CHANGELOG.md section '## $version' has more than one 'Published:' line"
  exit 1
fi

published=""
while IFS= read -r name; do
  # Each name between commas, without the spaces around it.
  name="$(sed 's/^[[:space:]]*//; s/[[:space:]]*$//' <<< "$name")"
  if ! has "$packages" "$name"; then
    fail "CHANGELOG.md '## $version' publishes '$name', which is not a package ($(listed "$packages"))"
  elif has "$published" "$name"; then
    fail "CHANGELOG.md '## $version' names $name twice"
  else
    published="${published:+$published$'\n'}$name"
  fi
done < <(tr ',' '\n' <<< "${line#Published: }")
[[ -n "$published" ]] || fail "CHANGELOG.md '## $version' publishes no package"
# An OpenTelemetry package needs its lowest client on the registry.
at_floor="$(published_by "$client_floor")"
while IFS= read -r name; do
  [[ "$name" = *" OpenTelemetry" ]] || continue
  client="${name% OpenTelemetry}"
  has "$at_floor" "$client" ||
    fail "CHANGELOG.md '## $version' publishes $name, which takes $client from $client_floor on, but $client_floor \
does not publish $client"
done <<< "$published"
# No client is published without an OpenTelemetry package that takes it: one of its minor (from 1.0 on, major) version.
with_line="$published"
while IFS= read -r earlier; do
  [[ "$(line_of "$earlier")" = "$(line_of "$version")" ]] || continue
  # CHANGELOG.md is read from main, so it can hold releases after this one.
  [[ "$(printf '%s\n' "$earlier" "$version" | sort -V | tail -n 1)" = "$version" ]] || continue
  with_line+=$'\n'"$(published_by "$earlier")"
done < <(awk '$1 == "##" && $2 ~ /^[0-9]+\.[0-9]+\.[0-9]+$/ { print $2 }' CHANGELOG.md)
while IFS= read -r name; do
  [[ "$name" != *" OpenTelemetry" ]] || continue
  has "$with_line" "$name OpenTelemetry" ||
    fail "CHANGELOG.md '## $version' publishes $name without $name OpenTelemetry, whose earlier versions do not take it"
done <<< "$published"

if [[ -n "$package" ]] && ! has "$published" "$package"; then
  fail "$version does not publish $package (Published: $(listed "$published")): nothing to do"
fi

[[ "$failed" = false ]] || exit 1
echo "$published"
