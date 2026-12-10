#!/usr/bin/env bash
# Runs before every job on this runner (ACTIONS_RUNNER_HOOK_JOB_STARTED, set in the image).
# Rejects jobs for pull requests whose head is in another repository. The workflow's `if:`
# keeps fork PRs away too, but a fork PR can edit its workflow; it cannot edit this image.
set -euo pipefail

event="${GITHUB_EVENT_PATH:-}"
[[ -n "$event" && -r "$event" ]] || { echo '::error::job-started hook: no event payload' >&2; exit 1; }

python3 -I - "$event" "${GITHUB_REPOSITORY:-}" <<'PY'
import json, sys
path, repository = sys.argv[1], sys.argv[2]
try:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("not a JSON object")
except (OSError, ValueError) as error:
    print(f"::error::job-started hook: unreadable event payload: {error}", file=sys.stderr)
    sys.exit(1)
base = (payload.get("repository") or {}).get("full_name") or repository
heads = []
pr = payload.get("pull_request")
if pr is not None:
    heads.append(((pr.get("head") or {}).get("repo") or {}).get("full_name"))
elif (payload.get("issue") or {}).get("pull_request"):
    # A comment on a pull request names no head repository, so it cannot be verified.
    heads.append(None)
run = payload.get("workflow_run")
if run is not None:
    heads.append((run.get("head_repository") or {}).get("full_name"))
for head in heads:
    if not base or head != base:
        print(f"::error::self-hosted runner refuses code from {head or 'an unknown repository'}"
              f" (base {base or 'unknown'})", file=sys.stderr)
        sys.exit(1)
PY
