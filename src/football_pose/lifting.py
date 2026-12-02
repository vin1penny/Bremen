"""Auditable player-relative 3D exports from existing canonical 2D archives."""
from collections import Counter
from contextlib import ExitStack
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from football_pose.archive import read_archive
from football_pose.artifacts import sha256_file, stable_hash
from football_pose.jobs import atomic_write_json
from football_pose.lifting_backend import H36M_JOINTS, H36M_PARENTS, VideoPoseLifter
from football_pose.lifting_config import PoseLiftingConfig
from football_pose.lifting_tracks import frame_metadata, prepare_tracks
from football_pose.model_mapping import COCO_KEYPOINT_NAMES


INPUT_JOINT = pa.struct([(name, pa.float64()) for name in ("x", "y", "confidence", "input_x", "input_y")]
                        + [("observed", pa.bool_()), ("interpolated", pa.bool_())])
OUTPUT_JOINT = pa.struct([("name", pa.string()), ("x_m", pa.float64()), ("y_m", pa.float64()),
                         ("z_m", pa.float64()), ("inferred", pa.bool_())])
POSE_SCHEMA = pa.schema([
    ("prediction_index", pa.int64()),
    *[(key, pa.string()) for key in ("experiment_id", "pipeline_id", "model_id", "source_video_id",
                                    "source_id", "person_id", "track_id", "segment_id")],
    ("frame_index", pa.int64()), ("timestamp_seconds", pa.float64()),
    ("coordinate_space", pa.string()), ("units", pa.string()),
    ("input_coco17", pa.list_(INPUT_JOINT, 17)), ("joints_h36m17", pa.list_(OUTPUT_JOINT, 17)),
    ("observed_coco_joints", pa.int64()), ("interpolated_coco_joints", pa.int64()),
    ("temporal_context_fraction", pa.float64()),
], metadata={b"meaning": b"inferred pelvis-relative camera-space pose; nominal metres, not ground truth"})
AUDIT_FIELDS = ("prediction_index", "frame_index", "timestamp_seconds", "source_id", "person_id", "track_id",
                "segment_id", "status", "reason")
CSV_FIELDS = ("prediction_index", "frame_index", "timestamp_seconds", "segment_id", "joint_index", "joint_name",
              "x_m", "y_m", "z_m", "inferred", "observed_coco_joints", "interpolated_coco_joints",
              "temporal_context_fraction")


def implementation_hashes():
    package = Path(__file__).parent
    files = [package / "lifting.py", *sorted(package.glob("lifting_*.py")),
             package / "_vendor/videopose3d/model.py"]
    return {str(path.relative_to(package)): sha256_file(path) for path in files}


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def lift_archive(*, prediction_path: Path, summary: dict, config: PoseLiftingConfig,
                 output_root: Path, decisions_path: Path | None = None, backend_factory=None) -> dict:
    started = time.perf_counter()
    config.validate_paths()
    rows = read_archive(prediction_path)
    frames = frame_metadata(summary, rows, config)
    on_pitch = config.input_selection == "on_pitch" or (
        config.input_selection == "auto" and summary.get("pitch_filter", {}).get("enabled", False))
    if on_pitch and decisions_path is None:
        raise ValueError("The selected pitch-filtered run has no saved pitch decisions")
    provenance = {
        "schema": "football-pose-lifting-v1", "prediction_sha256": sha256_file(prediction_path),
        "decisions_sha256": sha256_file(decisions_path) if decisions_path else None,
        "frame_metadata_sha256": stable_hash(frames), "settings": config.model_dump(mode="json"),
        "on_pitch_selection": on_pitch, "checkpoint_sha256": sha256_file(config.checkpoint),
        "implementation": implementation_hashes(),
        "runtime": {name: _version(name) for name in ("torch", "numpy", "scipy")},
    }
    directory = output_root / stable_hash(provenance)[:20]
    paths = {"poses": directory / "poses-3d.parquet", "joints_csv": directory / "joints-3d.csv",
             "decisions": directory / "lifting-decisions.csv", "summary": directory / "summary.json"}
    if all(path.is_file() for path in paths.values()):
        return {**json.loads(paths["summary"].read_text()), "cache_hit": True,
                "wall_seconds": time.perf_counter() - started}
    decisions = pq.read_table(decisions_path).to_pylist() if decisions_path else None
    segments, audit = prepare_tracks(rows, frames, config, decisions, on_pitch=on_pitch)
    backend = (backend_factory() if backend_factory else VideoPoseLifter(config)) if segments else None
    directory.mkdir(parents=True, exist_ok=True)
    paths["summary"].unlink(missing_ok=True)
    temporary = {key: path.with_name(f".{path.name}.tmp-{uuid4().hex}")
                 for key, path in paths.items() if key != "summary"}
    lifted, interpolated, context_total, model_seconds = 0, 0, 0., 0.
    try:
        with ExitStack() as stack:
            parquet = stack.enter_context(pq.ParquetWriter(temporary["poses"], POSE_SCHEMA, compression="zstd"))
            csv_writer = csv.DictWriter(stack.enter_context(temporary["joints_csv"].open("w", newline="")), fieldnames=CSV_FIELDS)
            csv_writer.writeheader()
            for segment in segments:
                xyz_start = time.perf_counter()
                xyz, context = backend.predict(
                    np.stack([p["input_xy"] for p in segment]),
                    np.array([p["row"]["timestamp_seconds"] for p in segment]),
                    segment[0]["frame"]["source_width"], segment[0]["frame"]["source_height"],
                )
                model_seconds += time.perf_counter() - xyz_start
                if (xyz.shape != (len(segment), 17, 3) or not np.isfinite(xyz).all()
                        or np.asarray(context).shape != (len(segment),) or not np.isfinite(context).all()
                        or np.any(np.asarray(context) < 0) or np.any(np.asarray(context) > 1)):
                    raise ValueError("Invalid pose-lifting backend output")
                if not np.allclose(xyz[:, 0], 0., atol=1e-7):
                    raise ValueError("Pose-lifting backend did not centre the pelvis")
                output_rows = []
                for index, pose in enumerate(segment):
                    row = pose["row"]
                    lifted += 1
                    interpolated += int(pose["interpolated"].sum())
                    context_total += float(context[index])
                    output = {key: row.get(key) for key in (
                        "experiment_id", "pipeline_id", "model_id", "source_video_id", "source_id",
                        "person_id", "track_id", "frame_index", "timestamp_seconds")}
                    output.update(
                        prediction_index=pose["prediction_index"], segment_id=pose["segment_id"],
                        coordinate_space="pelvis_relative_camera", units="metres",
                        observed_coco_joints=int(pose["observed"].sum()),
                        interpolated_coco_joints=int(pose["interpolated"].sum()),
                        temporal_context_fraction=float(context[index]),
                        input_coco17=[{
                            "x": float(pose["xy"][j, 0]), "y": float(pose["xy"][j, 1]),
                            "confidence": float(pose["confidence"][j]),
                            "input_x": float(pose["input_xy"][j, 0]), "input_y": float(pose["input_xy"][j, 1]),
                            "observed": bool(pose["observed"][j]), "interpolated": bool(pose["interpolated"][j]),
                        } for j in range(17)],
                        joints_h36m17=[{"name": name, "x_m": float(xyz[index, j, 0]),
                                        "y_m": float(xyz[index, j, 1]), "z_m": float(xyz[index, j, 2]),
                                        "inferred": True} for j, name in enumerate(H36M_JOINTS)],
                    )
                    output_rows.append(output)
                    pose["audit"].update(status="lifted", reason="estimated_3d_pose")
                    for j, joint in enumerate(output["joints_h36m17"]):
                        csv_writer.writerow({**{key: output[key] for key in CSV_FIELDS if key in output},
                                             "joint_index": j, "joint_name": joint["name"],
                                             **{key: joint[key] for key in ("x_m", "y_m", "z_m", "inferred")}})
                parquet.write_table(pa.Table.from_pylist(output_rows, schema=POSE_SCHEMA))
            writer = csv.DictWriter(stack.enter_context(temporary["decisions"].open("w", newline="")), fieldnames=AUDIT_FIELDS)
            writer.writeheader()
            writer.writerows(audit)
        for key, path in temporary.items():
            os.replace(path, paths[key])
        reasons = Counter(row["reason"] for row in audit)
        result = {
            "status": "COMPLETE", "source_predictions": len(rows), "lifted_poses": lifted,
            "lifted_segments": len(segments), "interpolated_input_joints": interpolated,
            "coverage": lifted / len(rows) if rows else None,
            "decision_counts": dict(reasons), "mean_temporal_context_fraction": context_total / lifted if lifted else None,
            "model_seconds": model_seconds, "wall_seconds": time.perf_counter() - started,
            "outputs": {key: str(path) for key, path in paths.items()}, "provenance": provenance, "cache_hit": False,
            "skeleton": {"input": "COCO17", "input_names": list(COCO_KEYPOINT_NAMES),
                         "output": "Human3.6M17", "output_names": list(H36M_JOINTS), "parents": list(H36M_PARENTS),
                         "root": "pelvis", "axes": "camera: x right, y down, z forward", "units": "nominal metres"},
            "meaning": {
                "coordinates": "pelvis-centred camera axes; not pitch/global or player-facing body axes",
                "scale": "learned from Human3.6M; not independently calibrated for this player/camera",
                "confidence": "input 2D scores/support only; every output joint is inferred, no calibrated 3D confidence",
                "tracking": "segment IDs are local associations, not confirmed player identities",
                "context": "fraction of temporal receptive field within the observed track span; ends repeat boundary poses",
                "evaluation": "no reference data used; lifting success does not add detected keypoints or alter detection metrics",
            },
        }
        atomic_write_json(paths["summary"], result)
        return result
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)


def lift_summary(summary: dict, config: PoseLiftingConfig, output_root: Path) -> dict:
    if not config.enabled:
        return {"enabled": False, "status": "DISABLED", "jobs": []}
    started = time.perf_counter()
    jobs, backends = [], []
    def backend():
        if not backends:
            backends.append(VideoPoseLifter(config))
        return backends[0]
    for job in summary.get("jobs", []):
        entry = {"job_id": job["job_id"], "model_id": job["model_id"]}
        if job["status"] != "COMPLETE":
            entry.update(status="SKIPPED", reason="2D inference job not COMPLETE")
        else:
            try:
                outputs = job["outputs"]
                entry.update(lift_archive(prediction_path=Path(outputs["parquet"]), summary=summary, config=config,
                                          output_root=output_root,
                                          decisions_path=Path(outputs["pitch_decisions"]) if outputs.get("pitch_decisions") else None,
                                          backend_factory=backend))
            except (ValueError, OSError, KeyError, RuntimeError, ImportError) as error:
                entry.update(status="FAILED", error=str(error))
        jobs.append(entry)
    return {"enabled": True, "status": "COMPLETE" if jobs and all(j["status"] == "COMPLETE" for j in jobs) else "INCOMPLETE",
            "jobs": jobs, "wall_seconds": time.perf_counter() - started}


def lift_report(report_path: Path, config: PoseLiftingConfig, output_root: Path) -> Path:
    if not config.enabled:
        raise ValueError("Set pose_lifting.enabled to true")
    report = json.loads(report_path.read_text())
    conditions = report.get("conditions", [{"method": report.get("configuration", {}).get("name"), "summary": report}])
    results = []
    for condition in conditions:
        result = (lift_summary(condition["summary"], config, output_root / "jobs") if condition.get("summary") else
                  {"status": "SKIPPED", "reason": "no saved 2D summary", "jobs": []})
        results.append({"method": condition.get("method"), **result})
    identity = stable_hash({"source_report": sha256_file(report_path), "settings": config.model_dump(mode="json"),
                            "implementation": implementation_hashes()})[:16]
    path = output_root / f"lifting-{identity}.json"
    atomic_write_json(path, {"source_report": str(report_path.resolve()), "conditions": results,
                            "success": bool(results) and all(c["status"] == "COMPLETE" for c in results)})
    return path
