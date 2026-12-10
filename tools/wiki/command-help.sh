#!/usr/bin/env bash
# Print the wiki page "Command-Help" (Markdown) from the help text of every
# command in the aig command table.
#
# Usage: tools/wiki/command-help.sh BUILD/aig > Command-Help.md
#
# The command names come from kCommands in src/cli/command_loop.cpp, so a new
# command appears here without editing this script. The page is printed only
# after every command's help succeeded, so a failure never leaves a partial page.
#
# Commands (the real passes and operations) come first, one section each;
# a final section lists the aliases.
# Aliases are names that only stand for another command (a second name for the
# same handler, such as b -> balance) or for a fixed sequence of other commands
# (a handler that calls at least two distinct engine methods, all of them other
# commands' methods, such as resyn2rs), plus every named flow in kFlows.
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

# Named flows: entries in kFlows start a line with {"name", "description".
flow_block=$(sed -n '/^const Flow kFlows\[\]/,/^};/p' "$table")
flow_names=$(grep -o '^ *{"[a-z_0-9]*",' <<<"$flow_block" | sed 's/^ *{"\([a-z_0-9]*\)",/\1/' || true)
flow_entries=$(grep -c '^ *{"' <<<"$flow_block" || true)
flow_parsed=$(grep -c . <<<"$flow_names" || true)
[[ $flow_parsed -gt 0 && $flow_parsed -eq $flow_entries ]] ||
  fail "parsed $flow_parsed of $flow_entries named flows in $table; update the parser"
while read -r name; do
  ! grep -qx "cmd_[a-z_0-9]* $name" <<<"$pairs" || fail "named flow $name shadows a command"
done <<<"$flow_names"

# Names sharing a handler are one command. Its main name equals the handler's
# suffix (cmd_balance -> balance), else it is the first name; the other names
# are short aliases of it.
declare -A names=()
order=()
while read -r handler name; do
  [[ -v "names[$handler]" ]] || order+=("$handler")
  names[$handler]+="${names[$handler]:+ }$name"
done <<<"$pairs"

main_of() {
  local -a all
  read -r -a all <<<"${names[$1]}"
  local main=${all[0]} n
  for n in "${all[@]}"; do [[ $n != "${1#cmd_}" ]] || main=$n; done
  echo "$main"
}

# The engine methods a handler calls (engine.balance(...) -> balance).
engine_calls() {
  awk -v h="$1" '
    $0 ~ "^Result<> " h "[(]" { inside = 1; print "@found" }
    inside {
      line = $0
      while (match(line, /engine[.][a-z_0-9]*[(]/)) {
        print substr(line, RSTART + 7, RLENGTH - 8)
        line = substr(line, RSTART + RLENGTH)
      }
    }
    inside && /^}/ { exit }
  ' "$table" | sort -u
}

# A handler is a fixed sequence of other commands when it calls at least two
# distinct engine methods, none of its own name, all of them other commands.
# A handler whose body is not found fails the page instead of guessing.
is_sequence() {
  local handler=$1 own=${1#cmd_} calls c
  calls=$(engine_calls "$handler")
  grep -qx '@found' <<<"$calls" || fail "no body for $handler in $table; update the parser"
  calls=$(grep -vx '@found' <<<"$calls" || true)
  [[ $(grep -c . <<<"$calls") -ge 2 ]] || return 1
  while read -r c; do
    [[ $c != "$own" && -v "names[cmd_$c]" ]] || return 1
  done <<<"$calls"
}

help_of() {
  local out
  out=$(printf '%s -h\n' "$1" | "$binary") || fail "'$1 -h' exited with an error"
  [[ $(tail -n 1 <<<"$out") == ok ]] || fail "'$1 -h' did not end with ok"
  out=$(sed '$d' <<<"$out" | strip_trailing_blanks)
  grep -q '[^[:space:]]' <<<"$out" || fail "'$1 -h' printed no help"
  printf '%s\n' "$out"
}

top=$("$binary" --help) || fail "'--help' exited with an error"
[[ -n $top ]] || fail "'--help' printed nothing"

commands=()
sequences=()
short_rows=()
declare -A short_of=()
for handler in "${order[@]}"; do
  main=$(main_of "$handler")
  read -r -a all <<<"${names[$handler]}"
  for n in "${all[@]}"; do
    [[ $n == "$main" ]] && continue
    short_rows+=("| \`$n\` | \`$main\` |")
    short_of[$main]+="${short_of[$main]:+ }\`$n\`"
  done
  if is_sequence "$handler"; then
    sequences+=("$main")
  else
    commands+=("$main")
  fi
done

while read -r name; do sequences+=("$name"); done <<<"$flow_names"

page=$(
  echo "# 指令說明（自動產生）"
  echo
  echo "這一頁由 \`tools/wiki/command-help.sh\` 從 \`aig\` 執行檔產生，內容是每個指令 \`-h\` 的原文。不要手動修改；旗標變動時重新產生。"
  echo
  echo "產生時的原始碼 commit 為 \`$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)\`。各指令的白話說明見 [指令總覽](Command-Reference)。"
  echo
  echo "每個指令一節；只代表其他指令的名稱列在最後的「別名」一節。"
  echo
  echo "## aig"
  echo
  echo '```text'
  strip_trailing_blanks <<<"$top"
  echo '```'
  for main in "${commands[@]}"; do
    echo
    echo "## $main"
    echo
    if [[ -v "short_of[$main]" ]]; then
      echo "別名：${short_of[$main]}"
      echo
    fi
    echo '```text'
    help_of "$main"
    echo '```'
  done
  echo
  echo "## 別名"
  echo
  echo "別名只代表另一個指令，或一串固定的指令。"
  if [[ ${#short_rows[@]} -gt 0 ]]; then
    echo
    echo "| 別名 | 等於 |"
    echo "| --- | --- |"
    printf '%s\n' "${short_rows[@]}"
  fi
  for main in "${sequences[@]}"; do
    echo
    echo "### $main"
    echo
    echo "依序執行一串固定的指令，展開後的順序見 [指令總覽](Command-Reference#別名)。"
    echo
    echo '```text'
    help_of "$main"
    echo '```'
  done
)
printf '%s\n' "$page"
