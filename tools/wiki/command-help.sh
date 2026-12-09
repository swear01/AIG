#!/usr/bin/env bash
# Print the wiki page "Command-Help" (Markdown) from the help text of every
# command in the aig command table.
#
# Usage: tools/wiki/command-help.sh BUILD/aig > Command-Help.md
#
# The command names come from kCommands in src/cli/command_loop.cpp, so a new
# command appears here without editing this script.
set -euo pipefail

if [[ $# -ne 1 || ! -x $1 ]]; then
  echo "usage: $0 path/to/aig" >&2
  exit 2
fi
binary=$1
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
table=$root/src/cli/command_loop.cpp

# Entries look like {"read", cmd_read}; skip aliases that share a handler.
mapfile -t names < <(sed -n '/^const Command kCommands\[\]/,/^};/p' "$table" |
  grep -o '{"[a-z_0-9]*", *cmd_[a-z_0-9]*}' |
  sed 's/{"\([a-z_0-9]*\)", *\(cmd_[a-z_0-9]*\)}/\2 \1/' |
  awk '!seen[$1]++ { print $2 }')
if [[ ${#names[@]} -eq 0 ]]; then
  echo "$0: no commands found in $table" >&2
  exit 1
fi

help_of() {
  # Every reply ends with exactly one "ok" line; drop it and surrounding blanks.
  local out
  out=$(printf '%s -h\n' "$1" | "$binary")
  if [[ $(tail -n 1 <<<"$out") != ok ]]; then
    echo "$0: '$1 -h' did not end with ok" >&2
    exit 1
  fi
  sed '$d' <<<"$out" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}'
}

echo "# 指令說明（自動產生）"
echo
echo "這一頁由 \`tools/wiki/command-help.sh\` 從 \`aig\` 執行檔產生，內容是每個指令 \`-h\` 的原文。不要手動修改；旗標變動時重新產生。"
echo
echo "產生時的原始碼 commit \`$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)\`。各指令的白話說明見 [指令參考](Command-Reference)。"
echo
echo "## aig"
echo
echo '```text'
"$binary" --help | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}'
echo '```'
for name in "${names[@]}"; do
  echo
  echo "## $name"
  echo
  echo '```text'
  help_of "$name"
  echo '```'
done
