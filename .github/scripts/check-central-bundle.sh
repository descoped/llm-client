#!/usr/bin/env bash
# Checks the bundle that a release uploads to Maven Central, before it is uploaded (.github/workflows/release.yml, and
# RELEASING.md). The bundle must hold io.descoped.llm:llm-client at the version and nothing else: jar, POM, sources and
# Javadoc, each with its MD5 and SHA-1 and, when the bundle is signed, its signature (12 files unsigned, 16 files
# signed). Every file is counted against Central's monthly budget of the Descoped namespace, and a version on Central
# can never be removed, so an extra file stops the release here.
#
#   .github/scripts/check-central-bundle.sh java/target/central-publishing/central-bundle.zip 0.1.0 [signed]
#
# With `signed`, as the release workflow calls it, a bundle without signatures is refused too.
set -euo pipefail

bundle="$1"
version="$2"
required="${3:-}"

artifact="llm-client"
prefix="io/descoped/llm/$artifact/$version"

listing="$(unzip -Z1 "$bundle" | command grep -v '/$' | sort)"
signed=false
command grep -q '\.asc$' <<< "$listing" && signed=true
if [[ "$required" = signed ]] && [[ "$signed" != true ]]; then
  echo "::error::The bundle is not signed"
  exit 1
fi

expected="$(
  for file in "$artifact-$version.jar" "$artifact-$version.pom" "$artifact-$version-sources.jar" \
      "$artifact-$version-javadoc.jar"; do
    echo "$prefix/$file"
  done
)"
expected="$(
  while read -r file; do
    echo "$file"; echo "$file.md5"; echo "$file.sha1"
    if [[ "$signed" = true ]]; then
      echo "$file.asc"
    fi
  done <<< "$expected" | sort
)"

if [[ "$listing" != "$expected" ]]; then
  echo "::error::The bundle does not hold io.descoped.llm:$artifact:$version and nothing else:"
  diff <(echo "$expected") <(echo "$listing") || true
  exit 1
fi

if unzip -p "$bundle" "$prefix/$artifact-$version.pom" | command grep -qi '<distributionManagement'; then
  echo "::error::The bundled POM must not contain <distributionManagement>"
  exit 1
fi

files="$(wc -l <<< "$listing" | tr -d ' ')"
echo "The bundle holds 1 jar module ($artifact:$version) in $files files,$([[ "$signed" = true ]] || echo ' not') signed"
