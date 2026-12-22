#!/usr/bin/env bash
# Says which packages the next release publishes (RELEASING.md, "The release cycle"): for each of the ten packages, the
# version last published, from the `Published:` lines of CHANGELOG.md, and the files its users get that changed since
# that version's tag. A change of the version number alone is none. Changes nothing.
#
#   .github/scripts/release-changes.sh                 # the working tree against the tags
#   .github/scripts/release-changes.sh v0.3.1 0.3.1    # a release that was made: its tag, and the version to leave out
set -euo pipefail -o noglob
cd "$(dirname "$0")/../.."

to="${1:-}"
leave_out="${2:-}"
current="$(sed -n 's/^version = "\([^"]*\)"/\1/p' rust/Cargo.toml | head -n 1)"

# The version of the latest CHANGELOG.md section that publishes the package $1.
last_published() {
  awk -v name="$1" -v skip="$leave_out" '
    /^## / { version = $2 }
    /^Published: / && version != skip {
      sub(/^Published: /, "")
      count = split($0, names, /[[:space:]]*,[[:space:]]*/)
      for (i = 1; i <= count; i++) if (names[i] == name) { print version; exit }
    }
  ' CHANGELOG.md
}

published=""
# $1 is the package, the rest what its users get: its code and its manifest.
package() {
  local name="$1" since numbers changed
  shift
  since="$(last_published "$name")"
  if [[ -z "$since" ]]; then
    echo "$name: never published"
    published="$published, $name"
    return
  fi
  if ! git rev-parse -q --verify "refs/tags/v$since^{commit}" > /dev/null; then
    echo "::error::the tag v$since is not in this clone: fetch the tags" >&2
    exit 1
  fi
  # Lines a release alone changes: the old and the new version, and what release:prepare writes into java/pom.xml.
  numbers="(${since//./\\.}|${current//./\\.}|-SNAPSHOT</version>|<tag>|<project\\.build\\.outputTimestamp>)"
  changed="$(git diff --numstat -I"$numbers" "v$since" ${to:+"$to"} -- "$@" ':!*_test.go' | awk '$1 + $2 > 0')"
  if [[ -z "$changed" ]]; then
    echo "$name: unchanged since $since"
  else
    echo "$name: changed since $since"
    awk '{ printf "  %-60s +%s -%s\n", $3, $1, $2 }' <<< "$changed"
    published="$published, $name"
  fi
}

package "Rust" rust/src rust/Cargo.toml
package "TypeScript" ts/src ts/package.json
package "Python" python/src python/pyproject.toml
package "Java" java/src/main java/pom.xml
package "Go" ':(glob)go/**/*.go' go/go.mod
package "Rust OpenTelemetry" otel/rust/src otel/rust/Cargo.toml
package "TypeScript OpenTelemetry" otel/ts/src otel/ts/package.json
package "Python OpenTelemetry" otel/python/src otel/python/pyproject.toml
package "Java OpenTelemetry" otel/java/src/main otel/java/pom.xml
package "Go OpenTelemetry" ':(glob)otel/go/**/*.go' otel/go/go.mod

echo
echo "Published: ${published#, }"
