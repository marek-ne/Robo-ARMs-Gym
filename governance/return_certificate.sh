#!/bin/bash
# After a passed lab run, write certificate.json back onto the class pull request branch.
set -euo pipefail

if [ ! -f certificate.json ]; then
  echo "No certificate.json"
  exit 0
fi
passed=$(python3 -c 'import json; print(json.load(open("certificate.json")).get("passed"))')
if [ "$passed" != "True" ]; then
  echo "Certificate did not pass. Nothing is copied back."
  exit 0
fi
if [ -z "${TOKEN:-}" ]; then
  echo "TEAM_WRITE_TOKEN is unset. The certificate stays on this gym pull request."
  exit 0
fi
echo "::add-mask::${TOKEN}"

body=$(gh pr view "$PR" --json body --jq '.body // ""')
team_url=$(printf '%s\n' "$body" | awk '/^Team-Pull-Request: / {print $2}')
team_branch=$(printf '%s\n' "$body" | awk '/^Team-Branch: / {print $2}')
team_path=$(printf '%s\n' "$body" | awk '/^Team-Skill-Path: / {print $2}')
if [ -z "$team_url" ] || [ -z "$team_branch" ] || [ -z "$team_path" ]; then
  echo "This gym pull request was not opened from the class repo."
  exit 0
fi

workdir=$(mktemp -d)
git clone --depth 1 --branch "$team_branch" "https://github.com/marek-ne/robo-hack-team.git" "$workdir/team"
cd "$workdir/team"
mkdir -p "$team_path"
cp "$GITHUB_WORKSPACE/certificate.json" "$team_path/certificate.json"
git config user.email "robo-hack@users.noreply.github.com"
git config user.name "robo-hack"
git add "$team_path/certificate.json"
if git diff --cached --quiet; then
  exit 0
fi
git commit -m "Record the passed lab certificate"
git push "https://x-access-token:${TOKEN}@github.com/marek-ne/robo-hack-team.git" "HEAD:${team_branch}"
number=${team_url##*/}
GH_TOKEN="$TOKEN" gh pr comment "$number" --repo marek-ne/robo-hack-team --body "The lab GPU passed. The certificate is now on this pull request. After you merge, the skill is copied to the public gym."
