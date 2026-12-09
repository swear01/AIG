#!/usr/bin/env bash
# Print the wiki page "Command-Help" (Markdown) from the help text of every
# command in the aig command table.
#
# Usage: tools/wiki/command-help.sh BUILD/aig > Command-Help.md
#
# The command names come from kCommands in src/cli/command_loop.cpp, so a new
# command appears here without editing this script. The page is printed only
# after every command's help succeeded, so a failure never leaves a partial page.
set -euo pipefail

if [[ $# -ne 1 || ! -f $1 || ! -x $1 ]]; then
  echo "usage: $0 path/to/aig" >&2
  exit 2
fi
binary=$1
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
table=$root/src/cli/command_loop.cpp

fail() {
  echo "$0: $*" >&2
  exit 1
}

# Drops trailing blank lines.
strip_trailing_blanks() { sed -e :a -e '/^\n*$/{$d;N;ba' -e '}'; }

# Entries look like {"read", cmd_read}. Every {"..." entry in the table must parse,
# so a change in the table's shape fails here instead of dropping commands.
block=$(sed -n '/^const Command kCommands\[\]/,/^};/p' "$table")
pairs=$(grep -o '{"[a-z_0-9]*", *cmd_[a-z_0-9]*}' <<<"$block" |
  sed 's/{"\([a-z_0-9]*\)", *\(cmd_[a-z_0-9]*\)}/\2 \1/' || true)
entries=$(grep -o '{"' <<<"$block" | wc -l || true)
parsed=$(grep -c . <<<"$pairs" || true)
[[ $parsed -gt 0 && $parsed -eq $entries ]] ||
  fail "parsed $parsed of $entries entries in $table; update the parser"

# Names sharing a handler are one command. Its section uses the name equal to
# the handler's suffix (cmd_balance -> balance), else the first name; the other
# names are listed as aliases.
declare -A names=()
order=()
while read -r handler name; do
  [[ -v "names[$handler]" ]] || order+=("$handler")
  names[$handler]+="${names[$handler]:+ }$name"
done <<<"$pairs"

help_of() {
  local out
  out=$(printf '%s -h\n' "$1" | "$binary") || fail "'$1 -h' exited with an error"
  [[ $(tail -n 1 <<<"$out") == ok ]] || fail "'$1 -h' did not end with ok"
  sed '$d' <<<"$out" | strip_trailing_blanks
}

top=$("$binary" --help) || fail "'--help' exited with an error"
[[ -n $top ]] || fail "'--help' printed nothing"

page=$(
  echo "# 指令說明（自動產生）"
  echo
  echo "這一頁由 \`tools/wiki/command-help.sh\` 從 \`aig\` 執行檔產生，內容是每個指令 \`-h\` 的原文。不要手動修改；旗標變動時重新產生。"
  echo
  echo "產生時的原始碼 commit 為 \`$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)\`。各指令的白話說明見 [指令參考](Command-Reference)。"
  echo
  echo "## aig"
  echo
  echo '```text'
  strip_trailing_blanks <<<"$top"
  echo '```'
  for handler in "${order[@]}"; do
    read -r -a all <<<"${names[$handler]}"
    main=${all[0]}
    for n in "${all[@]}"; do [[ $n != "${handler#cmd_}" ]] || main=$n; done
    others=()
    for n in "${all[@]}"; do [[ $n == "$main" ]] || others+=("\`$n\`"); done
    echo
    echo "## $main"
    echo
    if [[ ${#others[@]} -gt 0 ]]; then
      echo "別名：${others[*]}"
      echo
    fi
    echo '```text'
    help_of "$main"
    echo '```'
  done
)
printf '%s\n' "$page"
