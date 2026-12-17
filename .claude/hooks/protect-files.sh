#!/usr/bin/env bash
# PreToolUse: block direct edits to secrets, lock files and raw CDC WONDER snapshots.
# Exit 2 blocks the tool call and shows the message to Claude.
path=$(jq -r '.tool_input.file_path // .tool_input.notebook_path // empty')
[ -z "$path" ] && exit 0
rel=${path#"$CLAUDE_PROJECT_DIR"/}

case "$rel" in
  .env | .env.*)
    echo "Blocked: $rel holds secrets and is not edited by Claude." >&2 ;;
  pixi.lock | uv.lock)
    echo "Blocked: $rel is generated. Change the dependencies in pyproject.toml and run 'pixi install' instead." >&2 ;;
  data/raw/*)
    echo "Blocked: $rel is a raw CDC WONDER export. Replace it with a fresh download (see the refresh-cdc-data skill), never edit it." >&2 ;;
  *) exit 0 ;;
esac
exit 2
