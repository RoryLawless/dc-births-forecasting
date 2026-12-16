#!/usr/bin/env bash
# PostToolUse: format and lint each Python file Claude edits, and marimo-check notebooks.
# Calls the tools explicitly by path, because ruff's include list skips notebooks/.
# Exit 2 sends remaining problems back to Claude; formatting fixes are applied silently.
path=$(jq -r '.tool_input.file_path // empty')
case "$path" in *.py) ;; *) exit 0 ;; esac
[ -f "$path" ] || exit 0

bin="$CLAUDE_PROJECT_DIR/.pixi/envs/default/bin"
if [ -x "$bin/ruff" ]; then
  ruff=("$bin/ruff") marimo=("$bin/marimo") ty=("$bin/ty")
else
  ruff=(pixi run --frozen --manifest-path "$CLAUDE_PROJECT_DIR/pixi.toml" ruff)
  marimo=(pixi run --frozen --manifest-path "$CLAUDE_PROJECT_DIR/pixi.toml" marimo)
  ty=(pixi run --frozen --manifest-path "$CLAUDE_PROJECT_DIR/pixi.toml" ty)
fi

cd "$CLAUDE_PROJECT_DIR" || exit 0
"${ruff[@]}" format --quiet "$path"
problems=$("${ruff[@]}" check --fix --quiet "$path" 2>&1)
# Type errors: one line per diagnostic, reported only when ty fails.
if ! types=$("${ty[@]}" check --output-format concise "$path" 2>&1); then
  problems+=$types
fi

case "$path" in
  */notebooks/*.py)
    problems+=$("${marimo[@]}" check "$path" 2>&1) ;;
esac

if [ -n "$problems" ]; then
  printf 'Lint problems in %s:\n%s\n' "$path" "$problems" >&2
  exit 2
fi
exit 0
