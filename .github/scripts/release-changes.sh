#!/usr/bin/env bash
# Says which packages the next release publishes (RELEASING.md, "The release cycle"): for each of the ten packages, the
# version last published, from the `Published:` lines of CHANGELOG.md, and the files its users get that changed since
# that version's tag. A change of the version number alone is none. Changes nothing.
#
#   .github/scripts/release-changes.sh          # the working tree, for the next release
#   .github/scripts/release-changes.sh 0.3.1    # the same for a release that was made, from its tag
set -euo pipefail -o noglob
cd "$(dirname "$0")/../.."

release="${1:-}"
if [[ -n "$release" ]]; then
  manifest="$(git show "v$release:rust/Cargo.toml")"
else
  manifest="$(cat rust/Cargo.toml)"
fi
current="$(sed -n 's/^version = "\([^"]*\)"/\1/p' <<< "$manifest" | head -n 1)"

# The versions of CHANGELOG.md that were released before, newest first, each with its packages: "<version> <names>".
# Before its tag is made, the section of the next release is there but not released.
released="$(awk -v release="$release" '
  /^## [0-9]/ { version = $2; if (version == release) { below = 1; version = "" } }
  /^Published: / && version && (below || release == "") { sub(/^Published: /, ""); print version, $0 }
' CHANGELOG.md | while IFS= read -r line; do
  if git rev-parse -q --verify "refs/tags/v${line%% *}^{commit}" > /dev/null; then echo "$line"; fi
done)"
if [[ -z "$released" ]]; then
  echo "::error::no release before this one has its tag in this clone: fetch the tags" >&2
  exit 1
fi

# The version of the latest of them that published the package $1.
last_published() {
  awk -v name="$1" '
    {
      version = $1
      sub(/^[^ ]* /, "")
      count = split($0, names, /[[:space:]]*,[[:space:]]*/)
      for (i = 1; i <= count; i++) if (names[i] == name) { print version; exit }
    }
  ' <<< "$released"
}

published=""
# $1 is the package, the rest what its users get: its code and its manifest.
package() {
  local name="$1" since versions own changed
  shift
  since="$(last_published "$name")"
  if [[ -z "$since" ]]; then
    echo "$name: never published"
    published="$published, $name"
    return
  fi
  # The lines a release alone changes: the package's own version, and what release:prepare writes into java/pom.xml.
  versions="(${since//./\\.}|${current//./\\.})"
  own="^[[:space:]]*(export const )?\"?(version|Version|VERSION)\"?( =|:) \"$versions\""
  own="$own|<version>($versions|[0-9.]+-SNAPSHOT)</version>|<tag>|<project\\.build\\.outputTimestamp>"
  changed="$(git diff --numstat -I"$own" "v$since" ${release:+"v$release"} -- "$@" ':!*_test.go' | awk '$1 + $2 > 0')"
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
if [[ -z "$published" ]]; then
  echo "Nothing to publish."
else
  echo "Published: ${published#, }"
fi
