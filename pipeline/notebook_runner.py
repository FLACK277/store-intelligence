"""Notebook-friendly helpers for running Phase 2.

Example from a Jupyter cell opened in the ``store-intelligence`` folder:

    from pipeline.notebook_runner import run_phase2
    events = run_phase2(emit_mode="file")
    len(events)
"""

from __future__ import annotations

import os
from pathlib import Path

from pipeline.detect import (
    iter_clips,
    load_clip_start_times,
    load_json,
    load_pos_transactions,
    parse_timestamp,
    postprocess_billing_abandons,
    process_clip,
)
from pipeline.emit import make_sink


def run_phase2(
    *,
    clips_dir: str = "data/clips",
    layout_path: str = "data/store_layout.json",
    clip_start_times_path: str = "data/clip_start_times.json",
    pos_path: str = "data/pos_transactions.csv",
    emit_mode: str = "file",
    api_url: str = "http://localhost:8000",
    output_path: str = "outputs/events.jsonl",
    use_gpu: bool = True,
) -> list[dict]:
    """Run the Phase 2 pipeline from a notebook and return emitted events.

    Args:
        clips_dir: Directory containing video clips.
        layout_path: Path to the store layout JSON.
        clip_start_times_path: Path to clip start times JSON.
        pos_path: Path to POS transactions CSV.
        emit_mode: Sink mode — "file" or "api".
        api_url: Base URL for the API sink (used when emit_mode="api").
        output_path: Output path for the file sink (used when emit_mode="file").
        use_gpu: Whether to use GPU inference. Defaults to True; override with
            the USE_GPU env var by passing use_gpu=os.getenv("USE_GPU","true") == "true".
    """
    layout = load_json(layout_path)
    clip_starts = load_clip_start_times(clip_start_times_path)
    sink = make_sink(emit_mode=emit_mode, output_path=output_path, api_url=api_url)

    all_events: list[dict] = []
    for clip_path, store_id, camera_id in iter_clips(Path(clips_dir), layout):
        key = f"{store_id}/{camera_id}"
        camera = layout[store_id]["cameras"][camera_id]
        clip_start = clip_starts.get(key) or parse_timestamp(camera.get("clip_start_time"))
        all_events.extend(
            process_clip(
                clip_path=clip_path,
                store_id=store_id,
                camera_id=camera_id,
                layout=layout,
                sink=sink,
                clip_start=clip_start,
                use_gpu=use_gpu,
            )
        )

    postprocess_billing_abandons(all_events, load_pos_transactions(pos_path), sink)
    if hasattr(sink, "flush"):
        sink.flush()
    return getattr(sink, "emitted", all_events)