# Engineering Choices

## Decision 1: Detection Model Selection

### Options Considered

1. YOLOv8n - fastest, lowest VRAM, lower accuracy on crowded scenes.
2. YOLOv8s - balanced, slower than nano, better small-person and group detection.
3. RT-DETR - stronger transformer-based detector, higher VRAM and slower setup.
4. MediaPipe - fast CPU path, but not tuned for retail CCTV person detection.

### What AI Suggested

I prompted: "Given 1080p retail CCTV footage, face blur, group entry events, and an RTX 4060, compare YOLOv8n, YOLOv8s, RT-DETR, and MediaPipe for this challenge." The suggestion was to use YOLOv8s as the default detector because the GPU budget makes the speed difference acceptable and the evaluation cares more about semantically correct events than raw frame rate. It also suggested keeping a CPU fallback so the pipeline remains runnable on a clean machine.

### What I Chose and Why

I chose YOLOv8s for GPU runs and a smaller fallback when `USE_GPU=false`. The reason is that this project is not only counting people. It is converting detections into line-crossing events, zone dwell, billing queue events, and Re-ID transitions. Missing a person at the doorway can remove an entire session from the funnel; a small accuracy improvement at the detector level has a large downstream effect. The RTX 4060 has enough headroom for YOLOv8s plus OSNet-x0_25, so saving a few milliseconds per frame is less important than stable detections.

The decision also fits the challenge constraints. YOLOv8 is easy to install, has ByteTrack integration through Ultralytics, and gives confidence values that can be carried directly into the locked event schema. RT-DETR would be interesting for occlusion-heavy footage, but it increases setup and memory risk. MediaPipe would be attractive for a pure CPU prototype, but the retail camera angles and partial bodies make it less reliable as the core detector.

### Tradeoffs Accepted

The accepted tradeoff is slower CPU processing. A clean CPU-only run may take much longer than the GPU path, and that is documented as expected. Another tradeoff is that YOLO still fails under heavy occlusion, mirrored displays, and partial exits at the frame edge. The pipeline mitigates this with ByteTrack, Re-ID, and low-but-not-suppressed confidence handling, but it cannot make invisible people visible. I also kept the detection threshold configurable because lighting and camera height differ between stores.

### Real-Clip Validation Update

Before submission, I attempted to run the containerized pipeline against one mounted real clip, `CAM 5.mp4`, using a temporary one-clip directory so the full dataset would not run for hours on CPU. The attempt exposed a deployment issue rather than a model-quality result: `cv2` could not import in the slim image because `libxcb.so.1` was missing. I fixed the Dockerfile by installing the native OpenCV runtime libraries before `pip install`. This is the kind of failure I expect in production CV services: tests can validate schema and state-machine logic, but the real video path also needs container-level dependency checks.

I did not claim full ground-truth accuracy from this run. The remaining validation step is to rebuild the image cleanly, process a bounded clip window or one full camera clip, and compare emitted counts against a manual spot check. Until that is complete, the strongest verified parts are schema compliance, API behavior, event ingestion, analytics correctness on seeded data, and Docker wiring.

## Decision 2: Event Schema Design

### Options Considered

1. Flat event per person-frame - maximum detail, very high volume, expensive queries.
2. Session-level aggregate records - compact, but loses evidence and replayability.
3. Hybrid instantaneous events plus periodic dwell events - compact enough for API queries while preserving user movement.

### What AI Suggested

I prompted: "For a retail analytics challenge with entry, exit, dwell, queue, POS attribution, and anomaly endpoints, should events be frame-level, session-level, or hybrid?" The suggestion was to use the challenge's locked hybrid schema exactly: line-crossing events for ENTRY and EXIT, polygon events for ZONE_ENTER and ZONE_EXIT, periodic ZONE_DWELL events every 30 seconds, and sparse metadata for queue depth and session sequence. It warned that changing the schema would create hidden scoring risk even if the implementation looked cleaner.

### What I Chose and Why

I chose the hybrid event schema and made `app.models.EventIn` the source of truth. The detection pipeline calls `build_event`, which validates every emitted event against the same Pydantic model used by the ingestion API. That prevents a common failure mode in hackathon systems: the pipeline drifts from the API contract and produces JSON that looks reasonable but cannot be ingested.

Hybrid events are the right level of granularity for the required endpoints. Unique visitors and funnel stages need session-level reasoning through `visitor_id`, while heatmaps need per-zone dwell and visit frequency. Storing every frame would make the API slower and inflate the database. Storing only one session summary would hide whether a customer entered billing, abandoned the queue, or spent time in a specific product zone. The hybrid schema also preserves confidence and staff flags on every event, so downstream metrics can exclude staff and remain honest about model uncertainty.

### Tradeoffs Accepted

The biggest tradeoff is that dwell is quantized. A customer who spends 20 seconds in skincare can count as a zone visit but not a full dwell interval. That is acceptable because the challenge defines 30-second dwell events, and retail operations usually care more about sustained engagement than very short glances. Another tradeoff is that `session_seq` requires stateful processing; if clips are processed out of order, sequence numbers can become less meaningful. The API relies primarily on timestamps and visitor IDs, so incorrect sequence numbers are not fatal, but the field remains useful for debugging pipeline output.

## Decision 3: Re-ID and Session Construction

### Options Considered

1. Use ByteTrack IDs directly as visitor IDs - simple, but track resets inflate visitors.
2. Use camera-local trajectory heuristics - works for simple clips, weak for re-entry.
3. Use OSNet embeddings with a recent gallery - stronger Re-ID with bounded memory.
4. Use a global multi-camera tracker - powerful, but too complex for the time budget.

### What AI Suggested

I prompted: "Implement Phase 4 Re-ID for a retail CCTV pipeline. Explain the safe default for re-entry, cross-camera dedup, and staff matching." The suggestion was to add OSNet-x0_25 as a lazy embedding extractor, store recent L2-normalized embeddings per visitor, match new tracks by cosine similarity above `REID_THRESHOLD=0.70`, and evict gallery entries after `RE_ENTRY_WINDOW_SECONDS=300`. It also suggested keeping hue-based staff detection as a fallback if no staff reference gallery exists.

### What I Chose and Why

I chose the OSNet gallery approach but made it optional and lazy. The deterministic Re-ID tests use synthetic embeddings, so the core behavior is verified even when model weights are not present. Real video runs can use `OSNetEmbeddingExtractor`, which loads torchreid only when embeddings are requested. If torchreid or pretrained weights are unavailable, the pipeline prints a clear message and falls back to the Phase 2 trajectory path rather than crashing halfway through a demo.

The gallery stores the latest few embeddings per visitor and compares against the mean embedding. That makes matching less sensitive to a single bad crop. A returning person within the configured window emits `REENTRY` with the original `visitor_id`, which prevents double-counting. Cross-camera dedup uses the same embedding idea but only suppresses duplicate ENTRY events across different cameras within a short window. This is intentionally conservative: suppressing too aggressively would hide real visitors, while missing a dedup only mildly inflates counts.

### Tradeoffs Accepted

The main tradeoff is false positive Re-ID. Similar clothing, uniforms, or lighting can produce high cosine similarity for different people. I used a configurable threshold and a short eviction window to limit stale matches. A second tradeoff is that visitors returning after more than five minutes become new sessions. That is acceptable for store operations because a long absence is closer to a new visit than a quick re-entry. The staff gallery is also only as good as its reference crops; when no staff images exist, the system falls back to the hue heuristic and documents the limitation rather than pretending staff detection is solved.
