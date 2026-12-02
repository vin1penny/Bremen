"""Evaluate existing archives or attach presence metrics at the end of a run."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import time

from football_pose.artifacts import sha256_file, stable_hash
from football_pose.configuration import PitchFilterConfig
from football_pose.jobs import atomic_write_json
from football_pose.pitch_filter import PitchGeometryManifest, PreparedPitchGeometry
from football_pose.pitch_locations import export_pitch_locations
from football_pose.tracking_config import TrackingEvaluationConfig
from football_pose.tracking_evaluation import COUNTS, evaluate_locations, validate_frames
from football_pose.tracking_reference import load_reference


def source_frames(summary: dict, geometry: PitchGeometryManifest,
                  config: TrackingEvaluationConfig) -> list[dict]:
    """Prefer saved frame metadata; decode timestamps only if crops omitted frames."""
    if config.frames_jsonl:
        return validate_frames([json.loads(line) for line in config.frames_jsonl.read_text().splitlines()
                                if line.strip()], geometry)
    artifact = Path(summary.get("artifact", "")) / "frames.jsonl"
    if artifact.is_file():
        rows = [json.loads(line) for line in artifact.read_text().splitlines() if line.strip()]
        try:
            return validate_frames(rows, geometry)
        except ValueError:
            pass  # Crop-only metadata can omit source frames. Recover the full clock below.
    cache = config.cache_root / f"frames-{geometry.source_sha256}.json"
    if cache.is_file():
        return validate_frames(json.loads(cache.read_text())["frames"], geometry)
    source = Path(summary["configuration"]["input"])
    if not source.is_file():
        raise ValueError("A complete frames_jsonl is required when source video/full frame metadata is unavailable")
    if sha256_file(source) != geometry.source_sha256:
        raise ValueError("Source video and saved pitch geometry have different identities")
    import av

    rows = []
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate) if stream.average_rate else 0
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None and rate <= 0:
                raise ValueError("Source video has no usable timestamps or frame rate")
            rows.append({"frame_index": index,
                         "timestamp_seconds": max(0., float(frame.time) if frame.time is not None else index / rate),
                         "source_width": frame.width, "source_height": frame.height})
    rows = validate_frames(rows, geometry)
    atomic_write_json(cache, {"source_sha256": geometry.source_sha256, "frames": rows})
    return rows


def evaluate_summary_tracking(summary: dict, config: TrackingEvaluationConfig, output_root: Path) -> dict:
    """Keep inference status intact if evaluation fails; never turn failures into zero scores."""
    started = time.perf_counter()
    result = {"enabled": config.enabled, "status": "DISABLED", "jobs": []}
    if not config.enabled:
        return result
    jobs = summary.get("jobs", [])
    result["jobs"] = [{"job_id": job["job_id"], "model_id": job["model_id"],
                       "status": "PENDING" if job["status"] == "COMPLETE" else "SKIPPED"}
                      for job in jobs]
    try:
        config.validate_paths()
        geometry_path = Path(summary["pitch_filter"]["geometry"])
        manifest = PitchGeometryManifest.model_validate_json(geometry_path.read_text())
        geometry = PreparedPitchGeometry(manifest.geometry_id, geometry_path, manifest, True)
        frames = source_frames(summary, manifest, config)
        start = config.video_start_utc.timestamp()
        reference = load_reference(config, start + frames[0]["timestamp_seconds"] * config.time_scale,
                                   start + frames[-1]["timestamp_seconds"] * config.time_scale)
        pitch_config = PitchFilterConfig.model_validate(summary["configuration"]["pitch_filter"])
        for job, entry in zip(jobs, result["jobs"]):
            if entry["status"] == "SKIPPED":
                entry["reason"] = "inference job not COMPLETE"
                continue
            try:
                # The exporter validates provenance and reuses existing projection caches.
                outputs = job["outputs"]
                existing = outputs.get("player_locations")
                location_root = Path(existing).parent.parent if existing else output_root / "locations"
                locations = export_pitch_locations(
                    prediction_parquet=outputs["parquet"], decisions_parquet=outputs["pitch_decisions"],
                    geometry=geometry, config=pitch_config, output_root=location_root,
                )
                entry.update(evaluate_locations(
                    player_locations=locations.player_parquet, geometry_path=geometry_path, frames=frames,
                    reference=reference, config=config, output_root=output_root / "jobs",
                ))
            except (ValueError, OSError, KeyError, ImportError) as error:
                entry.update(status="FAILED", error=str(error))
        result["status"] = "COMPLETE" if result["jobs"] and all(
            entry["status"] == "COMPLETE" for entry in result["jobs"]
        ) else "INCOMPLETE"
    except (ValueError, OSError, KeyError, ImportError) as error:
        result.update(status="FAILED", error=str(error))
        for entry in result["jobs"]:
            if entry["status"] == "PENDING":
                entry.update(status="FAILED", error=str(error))
    result["wall_seconds"] = time.perf_counter() - started
    return result


def evaluate_report_tracking(report_path: Path, config: TrackingEvaluationConfig, output_root: Path) -> Path:
    if not config.enabled:
        raise ValueError("Set tracking_evaluation.enabled to true and supply its alignment settings")
    report = json.loads(report_path.read_text())
    conditions = report.get("conditions", [{"method": report.get("configuration", {}).get("name"),
                                            "summary": report}])
    results, rows = [], []
    for condition in conditions:
        summary = condition.get("summary")
        evaluation = (evaluate_summary_tracking(summary, config, output_root) if summary else
                      {"status": "SKIPPED", "reason": "no saved summary", "jobs": []})
        results.append({"method": condition.get("method"), **evaluation})
        for job in evaluation["jobs"]:
            complete = job["status"] == "COMPLETE"
            rows.append({"method": condition.get("method"), "model_id": job["model_id"],
                         "job_id": job["job_id"], "status": job["status"],
                         **{key: job.get("counts", {}).get(key) if complete else None for key in COUNTS},
                         **{key: job.get(key) if complete else None
                            for key in ("evaluated_frames", "total_frames", "precision", "recall", "hallucination_rate")},
                         "summary": job.get("outputs", {}).get("summary"), "error": job.get("error")})
    identity = stable_hash({"source_report": sha256_file(report_path), "settings": config.model_dump(mode="json"),
                            "results": [{"method": r["method"], "jobs": [j.get("outputs") for j in r["jobs"]]}
                                        for r in results]})[:16]
    directory = output_root / f"report-{identity}"
    directory.mkdir(parents=True, exist_ok=True)
    if rows:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (directory / "comparison.csv").write_text(stream.getvalue())
    path = directory / "evaluation.json"
    atomic_write_json(path, {"source_report": str(report_path.resolve()), "conditions": results,
                            "success": bool(results) and all(r["status"] == "COMPLETE" for r in results),
                            "comparison": rows})
    return path
