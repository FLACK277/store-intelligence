# Store Intelligence

Retail analytics platform for turning CCTV events and POS exports into store KPIs, funnels, heatmaps, anomaly flags, and live dashboards.

## Setup

Run everything from a clean checkout with these five commands:

```bash
# 1. Clone
git clone <repo-url> && cd store-intelligence

# 2. Start PostgreSQL, API, and web dashboard
docker compose up --build -d

# 3. Run the detection pipeline in the API container and ingest events
docker compose exec api ./pipeline/run.sh --clips-dir data/clips --layout data/store_layout.json --emit-mode api

# 4. Check metrics
curl http://localhost:8000/stores/STORE_BLR_002/metrics

# 5. Open the web dashboard
# http://localhost:8001
```

Docker loads the demo Phase 2 events and Brigade Bangalore POS export on startup when the files are present. The compose stack exposes the API at `http://localhost:8000` and the web dashboard at `http://localhost:8001`. For local development without Docker, set `DB_BACKEND=sqlite`, install requirements, and run `uvicorn app.main:app --reload`.

## Architecture

The system has four main stages: CCTV clips are processed by the detection pipeline, emitted as locked-schema events, ingested by the FastAPI service, and queried by analytics endpoints and dashboards. See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and AI-assisted decisions.

## Running the Detection Pipeline

Input is `data/clips/<store>/<camera>.mp4` plus `data/store_layout.json`. Output is either `outputs/events.jsonl` with `--emit-mode file` or batched `POST /events/ingest` calls with `--emit-mode api`.

Expected runtime for all clips is roughly 1.5 hours on GPU or 9 hours on CPU, depending on clip length and resolution. GPU memory use is expected to stay near 1.8 GB for YOLOv8s plus OSNet.

## API Endpoints

| Endpoint | Method | Purpose |
|---|---:|---|
| `/health` | GET | DB status, uptime, last event per store, stale feed list |
| `/events/ingest` | POST | Validates and stores up to 500 events per batch |
| `/stores/{id}/metrics` | GET | Visitors, conversion, dwell, queue depth, abandonment |
| `/stores/{id}/funnel` | GET | Entry to zone to billing to purchase funnel |
| `/stores/{id}/heatmap` | GET | Normalized zone frequency and average dwell |
| `/stores/{id}/anomalies` | GET | Queue spike, dead zone, stale feed, conversion and abandonment signals |

## Running Tests

```bash
pytest tests/ -v
pytest --cov=app --cov=pipeline --cov-report=term-missing --cov-fail-under=70
```

The unit suite uses in-memory SQLite, synthetic detections, and synthetic Re-ID embeddings, so Docker, video clips, and model weights are not required for test runs.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://store:store@db:5432/storedb` | PostgreSQL connection |
| `DB_BACKEND` | `postgres` | Use `sqlite` for local fallback |
| `USE_GPU` | `true` | GPU inference toggle |
| `DETECTION_THRESHOLD` | `0.35` | YOLO person confidence threshold |
| `REID_THRESHOLD` | `0.70` | OSNet visitor Re-ID match threshold |
| `STAFF_REID_THRESHOLD` | `0.80` | Staff gallery match threshold |
| `RE_ENTRY_WINDOW_SECONDS` | `300` | Re-ID gallery TTL for returning visitors |
| `CAMERA_DEDUP_WINDOW_SECONDS` | `30` | Cross-camera duplicate entry window |
| `POS_ATTRIBUTION_WINDOW_SECONDS` | `300` | POS conversion window after billing-zone presence |
| `EMIT_MODE` | `file` | Pipeline sink: `file` or `api` |
| `API_URL` | `http://localhost:8000` | API target for pipeline and dashboards |
| `DASHBOARD_REFRESH_SECONDS` | `5` | Dashboard polling interval |

## Dashboard

The terminal dashboard is available with:

```bash
API_URL=http://localhost:8000 python dashboard/live.py
```

A web dashboard is also included:

```bash
docker compose up --build -d dashboard
```

Then open `http://localhost:8001`. The web app polls the same API endpoints and also exposes `/dashboard/stream/{store_id}` as an SSE stream.

## Render Deployment

This repository includes a `render.yaml` blueprint for a free-tier demo deployment.

1. Push the repo to GitHub.
2. In Render, create a new Blueprint and point it at this repo.
3. Render will create two services:
	- `store-intelligence-api` for the FastAPI backend
	- `store-intelligence-dashboard` for the web dashboard
4. The API runs in demo mode with SQLite and phase 3 loading disabled, so it does not require a separate database.
5. After deployment, open the API URL at `/docs` and the dashboard URL at `/`.

Expected public URLs if you keep the default service names:

- `https://store-intelligence-api.onrender.com`
- `https://store-intelligence-dashboard.onrender.com`

If Render prompts you for environment variables, use:

- `DB_BACKEND=sqlite`
- `LOAD_PHASE3_DATA=false`
- `USE_GPU=false`
- `API_URL=https://store-intelligence-api.onrender.com`

## Demo Data

Phase 3 POS uses the Brigade Bangalore 10 April 2026 export, mapped to `STORE_BLR_002` for CCTV alignment. If running locally without Docker:

```bash
python -m scripts.load_phase3_data
```

You can also point explicitly at files:

```bash
PHASE3_POS_PATH="../datasets/Brigade_Bangalore_10_April_26 (1)bc6219c.csv" \
python -m scripts.load_phase3_data --events outputs/events.jsonl --pos "$PHASE3_POS_PATH"
```

## Known Limitations

- Cross-camera dedup accuracy depends on OSNet embedding quality and camera time alignment.
- Re-entry matching expires after five minutes, so longer absences become new sessions.
- Conversion attribution can produce false positives when visitors stand near billing without buying.
- Staff detection is best with reference crops and falls back to uniform hue matching otherwise.
- First real-video Re-ID run may need OSNet weights available locally or network access during setup.
- SQLite is for tests and demos; PostgreSQL is the intended runtime database.
