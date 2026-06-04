#!/bin/sh
set -e

if [ "${LOAD_PHASE3_DATA:-true}" = "true" ]; then
  python -m scripts.load_phase3_data \
    --events "${PHASE3_EVENTS_PATH:-outputs/events.jsonl}" \
    --pos "${PHASE3_POS_PATH:-data/pos_transactions.csv}"
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
