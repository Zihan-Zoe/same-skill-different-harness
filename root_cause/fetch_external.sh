#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
checkout="$repo_root/external/agent_diagnostics/AgentRx"
revision="7a18c79708e7671be15124460f4f7296107c2a55"
if [[ ! -d "$checkout/.git" ]]; then
  git clone https://github.com/microsoft/AgentRx.git "$checkout"
fi
git -C "$checkout" fetch origin "$revision"
git -C "$checkout" checkout --detach "$revision"
test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
printf '%s\n' "$checkout $revision"
