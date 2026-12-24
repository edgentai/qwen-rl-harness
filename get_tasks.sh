#!/usr/bin/env bash
# Download the ready-made task files from this repository's release, check them and unpack them into tasks/.
set -euo pipefail
cd "$(dirname "$0")"
BASE="${TASKS_URL:-https://github.com/edgentai/qwen-rl-harness/releases/download/tasks-v1}"
mkdir -p tasks
for name in pilot_open_v1 whiteboard_v1 open_wide_v1; do
  want=$(awk -v f="$name.jsonl" '$2 == f {print $1}' tasks.sha256)
  if [ -f "tasks/$name.jsonl" ]; then
    if [ "$(shasum -a 256 "tasks/$name.jsonl" | cut -d' ' -f1)" = "$want" ]; then echo "$name: already here"; continue; fi
    echo "tasks/$name.jsonl exists and is a different file. Move it away first." >&2; exit 1
  fi
  curl -fL --retry 5 -C - -o "tasks/$name.jsonl.gz" "$BASE/$name.jsonl.gz"
  gunzip -c "tasks/$name.jsonl.gz" > "tasks/$name.part"
  if [ "$(shasum -a 256 "tasks/$name.part" | cut -d' ' -f1)" != "$want" ]; then
    rm -f "tasks/$name.part" "tasks/$name.jsonl.gz"; echo "$name: checksum is wrong, run this again" >&2; exit 1
  fi
  mv "tasks/$name.part" "tasks/$name.jsonl"; rm "tasks/$name.jsonl.gz"
  echo "$name: $(wc -l < "tasks/$name.jsonl" | tr -d ' ') tasks"
done
