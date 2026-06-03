# System Architecture

## Overview

Store Intelligence turns retail CCTV and POS exports into operational metrics for store teams. The system is split into a detection pipeline, a locked event stream, an ingestion API, and analytics endpoints so that computer vision uncertainty is isolated from API query logic.

## Architecture Diagram

```mermaid
flowchart LR
  A["CCTV clips"] --> B["Detection pipeline"]
  B --> C["Locked events JSONL or API batches"]
  C --> D["FastAPI ingestion"]
  D --> E["PostgreSQL or SQLite"]
  F["POS CSV"] --> E
  E --> G["Metrics, funnel, heatmap, anomalies"]
  G --> H["Terminal and web dashboard"]
```

## Repository Layout Notes

The repository follows the suggested challenge layout for the core system: `pipeline/` contains detection, tracking, event emission, and the one-command runner; `app/` contains the FastAPI ingestion and analytics service; `tests/` contains the prompt-header test suite; and `docs/` contains the required DESIGN and CHOICES documents.

I added a few practical folders around that suggested structure. `dashboard/` contains the terminal and web live dashboards for the bonus requirement. `scripts/` contains startup and Phase 3 data-loading helpers used by Docker and local development. `data/` contains small configuration and demo inputs such as `store_layout.json` and clip start times, while the large CCTV clips are expected to be mounted from the evaluator's dataset and are not committed. `outputs/` contains a generated JSONL event sample so the API can be demonstrated without rerunning the full video pipeline.

## Pipeline Stages

Stage 1 is video detection. Input is `data/clips/<store>/<camera>.mp4`, output is tracked person observations with bounding boxes, confidence, staff flag, and optional OSNet embedding. The key components are YOLOv8, ByteTrack, OpenCV geometry, and the Phase 4 Re-ID gallery. The main failure mode is poor detection under occlusion or low light; the safe default is to keep low-confidence detections as long as they pass the configured threshold rather than inventing high confidence.

Stage 2 is event construction. Input is tracked observations plus `store_layout.json`, output is locked-schema events such as `ENTRY`, `ZONE_DWELL`, `BILLING_QUEUE_JOIN`, and `REENTRY`. The key component is `DetectionEventProcessor`, which tracks line crossings, zone membership, dwell timers, session sequence numbers, and Re-ID matches. Failure modes include camera time offset and track resets; Phase 4 mitigates these with appearance matching and a bounded gallery.

Stage 3 is ingestion. Input is JSON events from file or API batches, output is rows in the `events` table. The key components are Pydantic validation and idempotent insert behavior. The failure mode is a malformed mixed batch, handled by partial success responses with per-index errors.

Stage 4 is analytics. Input is events plus POS transactions, output is API responses for metrics, funnel, heatmap, anomalies, health, and dashboards. The key failure mode is demo data date drift, so Phase 3 anchors analytics to the latest loaded data day unless configured otherwise.

## Database Schema

The `events` table stores every generated event by `event_id`, `store_id`, `camera_id`, `visitor_id`, `event_type`, `timestamp`, `zone_id`, `dwell_ms`, `is_staff`, `confidence`, and `metadata`. The most important indexes are store plus timestamp for time-window scans, visitor ID for session reasoning, event type for funnel queries, and store plus event type for queue and entry counts.

The `pos_transactions` table stores `transaction_id`, `store_id`, `timestamp`, and `basket_value`. The store plus timestamp index supports conversion attribution, which searches for POS transactions near billing-zone events.

## Event Schema Design

The event schema is intentionally explicit rather than free-form. `event_id` gives idempotency, `visitor_id` gives a session key, `camera_id` preserves source traceability, and `confidence` keeps model uncertainty visible to downstream users. `zone_id` and `dwell_ms` let the API compute heatmaps without replaying video. `is_staff` is stored at event time so customer metrics can consistently exclude staff. The `metadata` object carries sparse fields like `queue_depth`, `sku_zone`, and `session_seq` without fragmenting the core schema.

The Phase 4 Re-ID design keeps `visitor_id` stable across track resets. A new track that matches a recent gallery embedding emits `REENTRY` instead of a second `ENTRY`, which prevents visitor inflation while preserving the fact that the customer returned.

## Known Limitations and Failure Modes

- Cross-camera dedup accuracy depends on OSNet confidence and camera time alignment.
- Re-entry window eviction at 5 minutes means longer absences create new sessions.
- Conversion attribution has a likely false-positive rate around 5-15 percent when visitors stand near billing without buying.
- Staff detection improves with reference crops but falls back to hue matching when the staff gallery is empty.
- Torchreid pretrained weights may need network access on first use; synthetic tests cover logic without downloading model weights.
- SQLite is useful for local demos and tests, while PostgreSQL remains the intended multi-user runtime.
- Camera layout polygons are manually configured, so bad layout coordinates produce bad zone metrics.

## Real-Clip Validation Notes

I attempted a Docker validation run against the mounted billing clip using:

```bash
docker compose exec -T api sh -lc "rm -rf /tmp/pipeline-one && mkdir -p /tmp/pipeline-one/STORE_BLR_002 && ln -s '/app/data/clips/STORE_BLR_002/CAM 5.mp4' '/tmp/pipeline-one/STORE_BLR_002/CAM 5.mp4' && USE_GPU=false EMIT_MODE=file python -m pipeline.detect --clips-dir /tmp/pipeline-one --layout data/store_layout.json --clip-start-times data/clip_start_times.json --pos datasets/'Brigade_Bangalore_10_April_26 (1)bc6219c.csv' --emit-mode file --output /tmp/cam5-validation-events.jsonl"
```

The run reached the real-video import path and failed before frame processing because the slim container was missing native OpenCV libraries: `libxcb.so.1`. The Dockerfile now installs `libgl1`, `libglib2.0-0`, and `libxcb1` before Python dependencies so that `cv2` can import in the container. This validation was useful because the API-only tests do not exercise native video decoding. A full accuracy validation still needs to be run after a clean image rebuild on a machine with stable Docker registry access, and CPU-only processing is expected to be slow for the full 1080p clips.

## AI-Assisted Decisions

### Decision 1: Re-ID Gallery Shape

Prompt used: "For Phase 4, implement OSNet Re-ID with a small gallery that handles re-entry and deterministic tests. What data structure should I use?"

What the LLM suggested: Keep a dictionary from `visitor_id` to a bounded list of recent embeddings, compare a new embedding against the mean embedding per visitor, and evict entries outside the configured re-entry window.

What I did: I accepted the structure and made it a `deque` per visitor with a configurable `max_embeddings_per_visitor`.

Why: Averaging the newest few embeddings is simple enough for a hackathon pipeline but more stable than matching only the last crop. A bounded deque makes memory predictable and matches the prompt's scalability note. The deterministic tests can use tiny synthetic vectors, so the logic is verified without relying on OSNet weights or video.

### Decision 2: Demo Analytics Window

Prompt used: "The Phase 3 data is dated April 10, 2026, but the current machine date is later. How should the metrics endpoint behave in a demo?"

What the LLM suggested: Keep the API response label as `window: today`, but anchor the actual window to the latest loaded event or POS date unless an environment variable forces wall-clock mode.

What I did: I implemented `analytics_day_window` with defaults for latest-data mode and explicit overrides via `ANALYTICS_WINDOW_MODE` or `PHASE3_ANALYTICS_DATE`.

Why: The challenge evaluates endpoints with static sample data. Returning empty metrics because the wall clock moved would hide working pipeline output. The override keeps production behavior available while making local demos reliable.

### Decision 3: Dashboard Scope

Prompt used: "For the final phase, should I build a terminal dashboard, a web dashboard, or both?"

What the LLM suggested: Build the terminal Textual dashboard first because it is explicitly requested, then add a minimal web dashboard only if it can reuse the same API endpoints without new backend state.

What I did: I built both. `dashboard/live.py` is the terminal dashboard, and `dashboard/web` is a small FastAPI app serving an HTML polling UI and an SSE stream endpoint.

Why: Both dashboards are thin API consumers. They do not introduce new storage, authentication, or business logic, so the extra surface area stays low. The terminal version satisfies the core bonus requirement, while the web version is useful during demos where a browser is already open.
