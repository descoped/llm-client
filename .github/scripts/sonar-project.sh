#!/usr/bin/env bash
# Makes sure a SonarCloud project exists, that its main branch is named `main`, and that it has a new code definition,
# before each analysis.
#
# Usage: SONAR_TOKEN=... sonar-project.sh <organization> <project key> <project name> [main branch name]
#
# SonarCloud creates a project with its main branch named `master`, and api/projects/create cannot name it. Once an
# analysis of `main` has created a second branch named `main`, the main branch can no longer be renamed to it. So this
# runs before every analysis:
#   - no project: create it (public), then rename its main branch;
#   - a project whose main branch is not yet named so, and no other branch of that name: rename the main branch;
#   - a project with the name on another branch: stop, and say what to do in SonarCloud.
# Then it sets the new code definition to the last NEW_CODE_DAYS days (30 unless set) when the project has another.
# SonarCloud's default, previous_version, needs a project version that this analysis does not set. The analysis runs
# on demand rather than per release, and the Go module has no version in a manifest, so a number of days gives every
# project the same rule.
# It changes nothing when the project is already right, and prints nothing then. The token needs the organization's
# "Create Projects" permission to create the project and "Administer" on the project to rename its main branch and to
# set its new code definition.
# The token is sent in a header read from standard input, so it is never on a command line or in the log.
set -euo pipefail

if [ $# -lt 3 ] || [ $# -gt 4 ]; then
  echo "usage: SONAR_TOKEN=... $0 <organization> <project key> <project name> [main branch name]" >&2
  exit 2
fi
organization=$1
project=$2
name=$3
branch=${4:-main}
days=${NEW_CODE_DAYS:-30}
host=${SONAR_HOST_URL:-https://sonarcloud.io}

# The token goes to https only, or to plain http on this machine (a stand-in of the API).
if ! python3 -I -c '
import sys, urllib.parse
parts = urllib.parse.urlsplit(sys.argv[1])
loopback = parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1", "localhost")
sys.exit(0 if (parts.scheme == "https" and parts.hostname) or loopback else 1)
' "$host"; then
  echo "::error::SONAR_HOST_URL must be an https URL, or http on 127.0.0.1, ::1 or localhost: $host" >&2
  exit 1
fi

case "$days" in
  '' | *[!0-9]* | 0*)
    echo "::error::NEW_CODE_DAYS must be a whole number of days from 1: $days" >&2
    exit 2 ;;
esac

if [ -z "${SONAR_TOKEN:-}" ]; then
  echo "::error::SONAR_TOKEN is empty: the SonarCloud token is not available to this run." >&2
  exit 1
fi

body=$(mktemp)
trap 'rm -f "$body"' EXIT

# api <GET|POST> <path> [name=value ...]: the response body is left in $body. On failure it explains and exits.
api() {
  local method=$1 path=$2 status pair
  shift 2
  # Parameters go in the form body of a POST (as SonarCloud advises) and in the query of a GET.
  local args=()
  [ "$method" = GET ] && args+=(--get)
  for pair in "$@"; do args+=(--data-urlencode "$pair"); done
  status=$(printf 'header = "Authorization: Bearer %s"\n' "$SONAR_TOKEN" |
    curl --silent --show-error --config - --request "$method" --output "$body" --write-out '%{http_code}' \
      "${args[@]}" "$host/$path") || {
    echo "::error::SonarCloud could not be reached ($method $path)." >&2
    exit 1
  }
  case "$status" in
    2??) return 0 ;;
    401)
      echo "::error::SonarCloud refused the token ($method $path, HTTP 401): it is missing, expired or revoked." >&2 ;;
    403)
      echo "::error::The token lacks a permission ($method $path, HTTP 403: $(errors)). Creating a project needs the" \
        "organization's 'Create Projects' permission, and renaming its main branch or setting its new code definition" \
        "needs 'Administer' on the project: grant them to the token's user in SonarCloud, or do it there by hand" \
        "(the project's Administration > Branches and Pull Requests, or Administration > New Code)." >&2 ;;
    *)
      echo "::error::SonarCloud answered HTTP $status to $method $path: $(errors)" >&2 ;;
  esac
  exit 1
}

# The messages of an error response, or its first line when it is not one.
errors() {
  python3 -I -c '
import json, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:
    print("; ".join(e.get("msg", "") for e in json.loads(text)["errors"]))
except Exception:
    print(text.strip().splitlines()[0] if text.strip() else "no body")
' "$body"
}

# The value of an expression over the response body, read with Python's json module.
# json <expression> [argument ...]: the arguments are sys.argv[2:].
json() {
  local expression=$1
  shift
  python3 -I -c "import json, sys; data = json.load(open(sys.argv[1], encoding='utf-8')); print($expression)" \
    "$body" "$@"
}

# The new code definition is the last $days days. The repository owns it: a project that has any other (SonarCloud's
# default is previous_version, which needs a sonar.projectVersion this analysis does not set) is set to it.
new_code() {
  api GET api/settings/values "component=$project" keys=sonar.leak.period.type,sonar.leak.period
  if [ "$(json '",".join(s.get("value", "") for s in sorted(data["settings"], key=lambda s: s["key"]))')" = \
    "$days,days" ]; then
    return 0
  fi
  # Two calls, value then type, as SonarCloud documents them. If the second fails, the next run sees the pair differ
  # and writes both again.
  api POST api/settings/set "component=$project" key=sonar.leak.period "value=$days"
  api POST api/settings/set "component=$project" key=sonar.leak.period.type value=days
  echo "Set the new code of the SonarCloud project $project to the last $days days."
}

api GET api/projects/search "organization=$organization" "projects=$project"
if [ "$(json 'sum(1 for c in data["components"] if c["key"] == sys.argv[2])' "$project")" = 0 ]; then
  api POST api/projects/create "organization=$organization" "project=$project" "name=$name" visibility=public
  api POST api/project_branches/rename "project=$project" "name=$branch"
  echo "Created the SonarCloud project $project with its main branch named $branch."
  new_code
  exit 0
fi

api GET api/project_branches/list "project=$project"
main=$(json 'next((b["name"] for b in data["branches"] if b.get("isMain")), "")')
other=$(json 'sum(1 for b in data["branches"] if b["name"] == sys.argv[2] and not b.get("isMain"))' "$branch")
if [ "$main" != "$branch" ]; then
  if [ "$other" != 0 ]; then
    echo "::error::The SonarCloud project $project has its main branch named '$main' and another branch named" \
      "'$branch', so the main branch cannot be renamed. In SonarCloud, open the project's Administration > Branches" \
      "and Pull Requests, delete the branch '$branch', then run this again (or rename the main branch to '$branch'" \
      "there)." >&2
    exit 1
  fi
  api POST api/project_branches/rename "project=$project" "name=$branch"
  echo "Renamed the main branch of the SonarCloud project $project from '$main' to '$branch'."
fi
new_code
