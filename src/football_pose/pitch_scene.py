"""Export offline animated 3D pitch scenes from saved predictions, without inference."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from football_pose.archive import read_archive
from football_pose.artifacts import sha256_file, stable_hash
from football_pose.configuration import PitchFilterConfig
from football_pose.jobs import atomic_write_json
from football_pose.lifting_backend import H36M_JOINTS, H36M_PARENTS
from football_pose.lifting_config import PoseLiftingConfig
from football_pose.lifting_tracks import frame_metadata
from football_pose.pitch_filter import PitchGeometryManifest, PreparedPitchGeometry
from football_pose.pitch_locations import export_pitch_locations
from football_pose.pitch_scene_geometry import camera_from_homography, place_skeleton
from football_pose.video import VideoSource


def write_viewer(scene: dict, path: Path) -> None:
    """No external scripts, CDN or video copies; JSON is safe in a script element."""
    payload = json.dumps(scene, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    html = Path(__file__).with_name("pitch_scene.html").read_text().replace("__SCENE_JSON__", payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_text(html)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _match_row(row, raw):
    for key in ("experiment_id", "pipeline_id", "model_id", "source_video_id", "source_id", "person_id", "frame_index"):
        if row[key] != raw[key]:
            raise ValueError(f"Mismatched prediction identity: {key}")
    if not np.isfinite(row["timestamp_seconds"]) or abs(row["timestamp_seconds"] - raw["timestamp_seconds"]) > 1e-5:
        raise ValueError("Mismatched prediction timestamp")


def build_scene(*, summary: dict, job: dict, lifting: dict, locations: list[dict],
                geometry: PitchGeometryManifest, start_seconds=0., duration_seconds=30., focal_length_px=None):
    if not np.isfinite([start_seconds, duration_seconds]).all() or start_seconds < 0 or not 0 < duration_seconds <= 300:
        raise ValueError("Select a finite source-time window of at most 300 seconds")
    raw_path = Path(job["outputs"]["parquet"])
    if sha256_file(raw_path) != lifting["provenance"]["prediction_sha256"]:
        raise ValueError("Lifting and source prediction hashes disagree")
    raw = read_archive(raw_path)
    if any(r["source_video_id"] not in {geometry.source_sha256, geometry.source_sha256[:16]} for r in raw):
        raise ValueError("Pitch geometry and predictions refer to different videos")
    config = PoseLiftingConfig.model_validate(lifting["provenance"]["settings"])
    selected_metadata = frame_metadata(summary, raw, config)
    if stable_hash(selected_metadata) != lifting["provenance"]["frame_metadata_sha256"]:
        raise ValueError("Frame metadata changed since pose lifting")
    metadata = dict(selected_metadata)
    frame_path = config.frames_jsonl or (Path(summary["artifact"]) / "frames.jsonl" if summary.get("artifact") else None)
    if frame_path and frame_path.is_file():
        for line in frame_path.read_text().splitlines():
            if line.strip():
                value = json.loads(line)
                clean = {key: value[key] for key in ("source_width", "source_height", "timestamp_seconds")}
                index = value["frame_index"]
                if index in metadata and metadata[index] != clean:
                    raise ValueError("Conflicting source frame clock")
                metadata[index] = clean
    source_path = Path(summary["configuration"]["input"])
    video_origin, source_end, complete_clock = None, None, False
    if source_path.is_file():
        if sha256_file(source_path) != geometry.source_sha256:
            raise ValueError("Original video and pitch geometry hashes disagree")
        source_video = VideoSource(source_path)
        info = source_video.probe()
        nominal_interval = 1 / float(info.average_rate or 30)
        # Cropping can omit frames with no proposals. Recover those timestamps from
        # the source, including an empty tail, without running any model.
        packets = source_video.frames()
        try:
            for packet in packets:
                if video_origin is None:
                    video_origin = packet.timestamp_seconds
                if packet.timestamp_seconds >= start_seconds + duration_seconds:
                    break
                clean = {"source_width": packet.source_width, "source_height": packet.source_height,
                         "timestamp_seconds": packet.timestamp_seconds}
                prior = metadata.get(packet.frame_index)
                if prior and (prior["source_width"] != packet.source_width or prior["source_height"] != packet.source_height
                              or abs(prior["timestamp_seconds"] - packet.timestamp_seconds) > 1e-5):
                    raise ValueError("Original video clock/dimensions disagree with saved metadata")
                metadata[packet.frame_index] = clean
                source_end = packet.timestamp_seconds + nominal_interval
        finally:
            packets.close()
        if source_end is None:
            raise ValueError("No source video frames in requested time window")
        complete_clock = True
    ordered = sorted(metadata)
    if not ordered:
        raise ValueError("No source frame clock available")
    if any(not np.isfinite(list(metadata[i].values())).all() or min(metadata[i].values()) < 0
           or min(metadata[i]["source_width"], metadata[i]["source_height"]) <= 0 for i in ordered):
        raise ValueError("Invalid source frame metadata")
    if any(metadata[b]["timestamp_seconds"] <= metadata[a]["timestamp_seconds"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Source frame timestamps are not strictly increasing")
    cadence = [((metadata[b]["timestamp_seconds"] - metadata[a]["timestamp_seconds"]) / (b - a))
               for a, b in zip(ordered, ordered[1:])]
    interval = float(np.median(cadence)) if cadence else 1 / 30
    frame_end = {i: metadata[i]["timestamp_seconds"] + interval for i in ordered}
    for a, b in zip(ordered, ordered[1:]):
        if b == a + 1:
            frame_end[a] = metadata[b]["timestamp_seconds"]
    chosen = [i for i in ordered if start_seconds <= metadata[i]["timestamp_seconds"] < start_seconds + duration_seconds]
    if not chosen:
        raise ValueError("No source frames in requested time window")
    source = {"name": source_path.name, "sha256": geometry.source_sha256, "size_bytes": None,
              "width": metadata[chosen[0]]["source_width"], "height": metadata[chosen[0]]["source_height"],
              "time_origin": metadata[ordered[0]]["timestamp_seconds"] if ordered[0] == 0 else 0.}
    if complete_clock:
        source["size_bytes"] = source_path.stat().st_size
        source["time_origin"] = video_origin
    lookup = {}
    for location in locations:
        index = location["prediction_index"]
        if index in lookup or not 0 <= index < len(raw):
            raise ValueError("Duplicate or invalid location prediction index")
        _match_row(location, raw[index])
        lookup[index] = location
    if len(lookup) != len(raw):
        raise ValueError("Locations must cover every raw prediction")
    poses = pq.read_table(lifting["outputs"]["poses"]).to_pylist()
    seen, by_frame, raw_counts = set(), defaultdict(list), Counter(r["frame_index"] for r in raw)
    for pose in poses:
        index = pose["prediction_index"]
        if index in seen or not 0 <= index < len(raw):
            raise ValueError("Duplicate or invalid lifting prediction index")
        seen.add(index)
        _match_row(pose, raw[index])
        if pose["coordinate_space"] != "pelvis_relative_camera" or pose["units"] != "metres":
            raise ValueError("Unsupported lifted coordinate space or units")
        if [joint["name"] for joint in pose["joints_h36m17"]] != list(H36M_JOINTS):
            raise ValueError("Unsupported lifted skeleton joint order")
        by_frame[pose["frame_index"]].append(pose)
    geometry_frames = {frame.frame_index: frame for frame in geometry.frames}
    if len(geometry_frames) != len(geometry.frames):
        raise ValueError("Duplicate pitch geometry frame")
    output_frames, counts = [], Counter()
    for index in chosen:
        frame = metadata[index]
        geo = geometry_frames.get(index)
        camera, error = None, None
        if geo is None or geo.homography is None or geo.source not in {"observed", "fallback"}:
            error = "pitch_geometry_unavailable"
        else:
            try:
                camera = camera_from_homography(geo.homography, frame["source_width"], frame["source_height"], focal_length_px)
            except ValueError as problem:
                error = str(problem)
        players, excluded = [], Counter()
        for pose in by_frame[index]:
            location = lookup[pose["prediction_index"]]
            reason = None
            if not location["kept"] or location["projection_status"] != "projected":
                reason = "not_a_kept_projected_player"
            elif not np.isfinite(np.array([location["pitch_x_m"], location["pitch_y_m"]], dtype=float)).all():
                reason = "invalid_ground_position"
            elif camera is None:
                reason = error
            if reason:
                excluded[reason] += 1
                continue
            xyz = np.array([[j["x_m"], j["y_m"], j["z_m"]] for j in pose["joints_h36m17"]])
            if not np.isfinite(xyz).all() or not np.allclose(xyz[0], 0., atol=1e-7):
                raise ValueError("Lifted pose must be finite and pelvis-centred")
            anchor_joints, anchor_note = (3, 6), "foot_midpoint_at_ground_anchor"
            if location["anchor_method"] == "ankle":
                # Recover which ankle contributed from its saved source-image point.
                original = raw[pose["prediction_index"]]
                distances = [np.linalg.norm(np.array([original["keypoints"][j]["x"], original["keypoints"][j]["y"]])
                                           - [location["image_x_px"], location["image_y_px"]]) for j in (15, 16)]
                if min(distances) > 1e-4 or abs(distances[0] - distances[1]) < 1e-8:
                    excluded["ambiguous_single_ankle_anchor"] += 1
                    continue
                anchor_joints = (6,) if distances[0] < distances[1] else (3,)
                anchor_note = "single_foot_at_ground_anchor"
            elif location["anchor_method"] != "ankles":
                anchor_note = "approximate_foot_midpoint_at_non_ankle_anchor"
            world = place_skeleton(xyz, camera["camera_to_pitch"], [location["pitch_x_m"], location["pitch_y_m"]], anchor_joints)
            players.append({"id": pose["segment_id"], "prediction_index": pose["prediction_index"],
                            "joints": np.round(world, 5).tolist(), "translation_m": world[0].tolist(),
                            "anchor_method": location["anchor_method"], "placement": anchor_note,
                            "temporal_context_fraction": pose["temporal_context_fraction"],
                            "interpolated_joints": pose["interpolated_coco_joints"]})
        excluded["not_lifted"] += raw_counts[index] - len(by_frame[index])
        counts.update(excluded)
        output_frames.append({"index": index, "time": frame["timestamp_seconds"], "until": frame_end[index],
                              "players": players, "raw_predictions": raw_counts[index],
                              "lifted_poses": len(by_frame[index]), "excluded": dict(excluded),
                              "camera": camera, "camera_error": error,
                              "geometry_source": geo.source if geo else "unavailable"})
    return {"schema": "football-pitch-scene-v1", "title": f'{job["model_id"]} · 3D pitch replay',
            "synthetic": False, "model_id": job["model_id"], "video": source,
            "pitch": {"length": 105., "width": 68., "axes": "pitch x/y as landmark template; z up; metres"},
            "joint_names": list(H36M_JOINTS), "parents": list(H36M_PARENTS),
            "frames": output_frames, "excluded": dict(counts),
            "timeline": {"start": start_seconds,
                         "end": min(start_seconds + duration_seconds, source_end) if complete_clock else start_seconds + duration_seconds,
                         "complete_source_clock": complete_clock,
                         "note": "Source clock recovered from video" if complete_clock else
                         "Original video unavailable at export: requested window retained; missing samples and tail are unknown"},
            "assumptions": ["Inferred pose and body scale; qualitative reconstruction, not ground truth.",
                            "Camera rotation estimated from pitch fit; centred principal point, square pixels, no lens distortion.",
                            "Lowest foot placed on ground: airborne height is not reconstructed.",
                            "Colours identify local pose segments, not confirmed players or teams.",
                            "Missing poses are hidden; no animation is invented across gaps."],
            "provenance": {"raw_prediction_sha256": sha256_file(raw_path),
                           "lifted_pose_sha256": sha256_file(lifting["outputs"]["poses"]),
                           "focal_length_px": focal_length_px,
                           "source_time_window": [start_seconds, start_seconds + duration_seconds]}}


def render_pitch_report(report_path: Path, output_root: Path, *, lifting_report: Path | None = None,
                        model: str | None = None, method: str | None = None,
                        start_seconds=0., duration_seconds=30., focal_length_px=None) -> Path:
    report = json.loads(report_path.read_text())
    if "source_report" in report and "conditions" in report and "configuration" not in report:
        # A standalone lifting index points back to its original experiment/screening.
        lifting_report = report_path
        report_path = Path(report["source_report"])
        report = json.loads(report_path.read_text())
    external = json.loads(lifting_report.read_text()) if lifting_report else None
    conditions = report.get("conditions", [{"method": report.get("configuration", {}).get("name"), "summary": report}])
    rendered, skipped = [], []
    for condition in conditions:
        if method is not None and condition.get("method") != method:
            continue
        summary = condition.get("summary")
        if not summary:
            skipped.append({"method": condition.get("method"), "reason": "missing_source_summary"})
            continue
        available = summary.get("pose_lifting", {}).get("jobs", [])
        if external:
            matching = [c for c in external["conditions"] if c.get("method") == condition.get("method")]
            if len(matching) > 1:
                raise ValueError("Ambiguous condition in lifting report")
            available = matching[0].get("jobs", []) if matching else []
        for job in summary.get("jobs", []):
            if model is not None and job["model_id"] != model:
                continue
            context = {"method": condition.get("method"), "model_id": job["model_id"], "job_id": job["job_id"]}
            matches = [entry for entry in available if entry["job_id"] == job["job_id"] and entry["model_id"] == job["model_id"]]
            if job["status"] != "COMPLETE" or len(matches) != 1 or matches[0]["status"] != "COMPLETE":
                skipped.append({**context, "reason": "needs_completed_2d_and_lifting_jobs"})
                continue
            try:
                geometry_path = Path(summary["pitch_filter"]["geometry"])
                geometry = PitchGeometryManifest.model_validate_json(geometry_path.read_text())
                locations = export_pitch_locations(
                    prediction_parquet=job["outputs"]["parquet"], decisions_parquet=job["outputs"]["pitch_decisions"],
                    geometry=PreparedPitchGeometry(geometry.geometry_id, geometry_path, geometry, True),
                    config=PitchFilterConfig.model_validate(summary["configuration"]["pitch_filter"]),
                    output_root=output_root / "locations")
                scene = build_scene(summary=summary, job=job, lifting=matches[0],
                                    locations=pq.read_table(locations.player_parquet).to_pylist(), geometry=geometry,
                                    start_seconds=start_seconds, duration_seconds=duration_seconds, focal_length_px=focal_length_px)
                scene["provenance"].update(geometry_sha256=sha256_file(geometry_path),
                                           locations_sha256=sha256_file(locations.player_parquet))
                scene["provenance"]["renderer"] = {name: sha256_file(Path(__file__).with_name(name))
                                                   for name in ("pitch_scene.py", "pitch_scene_geometry.py", "pitch_scene.html")}
                destination = output_root / stable_hash(scene)[:16]
                atomic_write_json(destination / "scene.json", scene)
                write_viewer(scene, destination / "viewer.html")
                rendered.append({**context, "viewer": str((destination / "viewer.html").resolve()),
                                 "scene": str((destination / "scene.json").resolve()),
                                 "frames": len(scene["frames"]),
                                 "displayed_poses": sum(len(f["players"]) for f in scene["frames"]),
                                 "excluded": scene["excluded"]})
            except (ValueError, OSError, KeyError) as error:
                skipped.append({**context, "reason": str(error)})
    index = output_root / "pitch-viewers.json"
    atomic_write_json(index, {"source_report": str(report_path.resolve()), "viewers": rendered,
                              "skipped": skipped, "success": bool(rendered) and not skipped})
    return index
