#!/bin/sh
set -eu

# Process all configured clips and emit locked-schema events.
# Usage:
#   ./pipeline/run.sh --clips-dir data/clips --layout data/store_layout.json --emit-mode file

CLIPS_DIR="data/clips"
LAYOUT="data/store_layout.json"
CLIP_START_TIMES="data/clip_start_times.json"
POS="data/pos_transactions.csv"
EMIT_MODE="${EMIT_MODE:-file}"
API_URL="${API_URL:-http://localhost:8000}"
OUTPUT="outputs/events.jsonl"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --clips-dir) CLIPS_DIR="$2"; shift 2 ;;
    --layout) LAYOUT="$2"; shift 2 ;;
    --clip-start-times) CLIP_START_TIMES="$2"; shift 2 ;;
    --pos) POS="$2"; shift 2 ;;
    --emit-mode) EMIT_MODE="$2"; shift 2 ;;
    --api-url) API_URL="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

python -m pipeline.detect \
  --clips-dir "$CLIPS_DIR" \
  --layout "$LAYOUT" \
  --clip-start-times "$CLIP_START_TIMES" \
  --pos "$POS" \
  --emit-mode "$EMIT_MODE" \
  --api-url "$API_URL" \
  --output "$OUTPUT"
