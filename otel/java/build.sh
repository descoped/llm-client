#!/bin/sh
# Builds this package together with llm-client as it is in this repository, and runs only this package's tests.
# Usage: build.sh [Maven goals], "test javadoc:javadoc" when none are given.
set -eu
cd "$(dirname "$0")"
[ $# -gt 0 ] || set -- test javadoc:javadoc
mvnw=../../java/mvnw
version=$("$mvnw" -q -f ../../java/pom.xml help:evaluate -Dexpression=project.version -DforceStdout)
"$mvnw" -B -f reactor.xml "$@" -Dllm-client.version="$version" \
  -Dtest='io.descoped.llm.client.otel.*Test' -Dsurefire.failIfNoSpecifiedTests=false
