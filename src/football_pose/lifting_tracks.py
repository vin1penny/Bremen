"""Conservative temporal association using only predicted 2D poses, never ground truth."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from football_pose.artifacts import load_artifact_manifest
from football_pose.domain import PredictionRecord
from football_pose.lifting_config import PoseLiftingConfig


def identity(row: dict) -> tuple:
    return row["frame_index"], row["source_id"], row["person_id"]


def frame_metadata(summary: dict, rows: list[dict], config: PoseLiftingConfig) -> dict[int, dict]:
    frames = {}
    artifact = Path(summary["artifact"]) if summary.get("artifact") else None
    path = config.frames_jsonl or (artifact / "frames.jsonl" if artifact else None)
    if artifact and (artifact / "artifact.json").is_file():
        source = load_artifact_manifest(artifact).source_sha256
        if any(row["source_video_id"] not in {source, source[:16]} for row in rows):
            raise ValueError("Frame artifact and predictions refer to different sources")
    if path and path.is_file():
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                value = json.loads(line)
                index = int(value["frame_index"])
                clean = {"source_width": int(value["source_width"]), "source_height": int(value["source_height"]),
                         "timestamp_seconds": float(value["timestamp_seconds"])}
                if index in frames and frames[index] != clean:
                    raise ValueError("Conflicting source dimensions/timestamps among frame packets")
                if (index < 0 or min(clean["source_width"], clean["source_height"]) <= 0
                        or not math.isfinite(clean["timestamp_seconds"]) or clean["timestamp_seconds"] < 0):
                    raise ValueError("Invalid source frame metadata")
                frames[index] = clean
    for row in rows:
        index = row["frame_index"]
        if index < 0 or not math.isfinite(row["timestamp_seconds"]) or row["timestamp_seconds"] < 0:
            raise ValueError("Invalid prediction frame index or timestamp")
        if config.image_width is not None:
            value = {"source_width": config.image_width, "source_height": config.image_height,
                     "timestamp_seconds": row["timestamp_seconds"]}
            if index in frames and any(frames[index][key] != value[key] for key in ("source_width", "source_height")):
                raise ValueError("Explicit image dimensions disagree with saved frame metadata")
            frames.setdefault(index, value)
        if index not in frames:
            raise ValueError("Original image dimensions are missing; supply frames_jsonl or image_width/image_height")
        if abs(frames[index]["timestamp_seconds"] - row["timestamp_seconds"]) > 1e-5:
            raise ValueError("Prediction timestamps disagree with source frame metadata")
    ordered = sorted({row["frame_index"] for row in rows})
    if any(frames[b]["timestamp_seconds"] <= frames[a]["timestamp_seconds"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Source timestamps must increase with frame indices")
    return {index: frames[index] for index in ordered}


def _pose(row, frame, threshold):
    xy = np.array([[point["x"], point["y"]] for point in row["keypoints"]], dtype=float)
    confidence = np.array([point["confidence"] for point in row["keypoints"]])
    observed = ((confidence >= threshold) & (confidence > 0) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0)
                & (xy[:, 0] < frame["source_width"]) & (xy[:, 1] < frame["source_height"]))
    scale = float(np.linalg.norm(np.ptp(xy[observed], axis=0))) if observed.any() else 0.
    return {"xy": xy, "confidence": confidence, "observed": observed, "scale": scale, "frame": frame}


def _distance(a, b, minimum):
    common = a["observed"] & b["observed"]
    if common.sum() < minimum or min(a["scale"], b["scale"]) <= 0:
        return float("inf")
    if not .5 <= a["scale"] / b["scale"] <= 2:
        return float("inf")
    return float(np.median(np.linalg.norm(a["xy"][common] - b["xy"][common], axis=1))
                 / min(a["scale"], b["scale"]))


def _links(previous, current, config):
    from scipy.optimize import linear_sum_assignment

    if not previous or not current:
        return {}
    costs = np.array([[_distance(a, b, config.minimum_tracking_joints) for b in current] for a in previous])
    if config.association == "provided_track_ids":
        for i, a in enumerate(previous):
            for j, b in enumerate(current):
                if a["row"].get("track_id") != b["row"].get("track_id"):
                    costs[i, j] = np.inf
    allowed = costs <= config.association_distance_ratio
    # Reject ambiguous row AND column choices before assigning anything.
    for i in range(len(previous)):
        values = np.sort(costs[i][allowed[i]])
        if len(values) > 1 and values[1] - values[0] <= config.ambiguity_margin:
            allowed[i] = False
    for j in range(len(current)):
        values = np.sort(costs[:, j][costs[:, j] <= config.association_distance_ratio])
        if len(values) > 1 and values[1] - values[0] <= config.ambiguity_margin:
            allowed[:, j] = False
    penalty = (min(len(previous), len(current)) + 1) * (config.association_distance_ratio + 1)
    matrix = np.full((len(previous), len(current) + len(previous)), penalty)
    matrix[:, :len(current)] = np.where(allowed, costs, penalty * 2)
    old, new = linear_sum_assignment(matrix)
    return {j: previous[i]["segment_id"] for i, j in zip(old, new) if j < len(current) and allowed[i, j]}


def prepare_tracks(rows: list[dict], frames: dict[int, dict], config: PoseLiftingConfig,
                   decisions: list[dict] | None = None, *, on_pitch: bool = False) -> tuple[list[list[dict]], list[dict]]:
    if len({identity(row) for row in rows}) != len(rows):
        raise ValueError("Source archive contains duplicate frame/source/person identities")
    if len({(row["experiment_id"], row["model_id"], row["source_video_id"]) for row in rows}) > 1:
        raise ValueError("Lift one source/experiment/model archive at a time")
    lookup = {identity(row): row for row in decisions} if decisions is not None else {}
    if decisions is not None and (len(lookup) != len(decisions) or set(lookup) != {identity(row) for row in rows}):
        raise ValueError("Pitch decisions must match all source predictions one-to-one")
    if on_pitch and decisions is None:
        raise ValueError("on_pitch lifting requires saved pitch decisions")
    audit, by_frame = [], defaultdict(list)
    for index, row in enumerate(rows):
        PredictionRecord.model_validate(row)
        item = {"prediction_index": index, **{key: row.get(key) for key in
                ("frame_index", "timestamp_seconds", "source_id", "person_id", "track_id")},
                "segment_id": None, "status": "pending", "reason": None}
        audit.append(item)
        decision = lookup.get(identity(row), {})
        if decision.get("classification") == "duplicate":
            item.update(status="excluded", reason="upstream_duplicate")
        elif on_pitch and not decision.get("kept"):
            item.update(status="excluded", reason="not_in_on_pitch_selection")
        else:
            pose = _pose(row, frames[row["frame_index"]], config.keypoint_confidence)
            if pose["observed"].sum() < config.minimum_tracking_joints or pose["scale"] <= 0:
                item.update(status="skipped", reason="insufficient_2d_support_for_tracking")
            else:
                by_frame[row["frame_index"]].append({**pose, "row": row, "audit": item, "prediction_index": index})
    segments, previous, previous_index = {}, [], None
    next_id = 0
    for frame_index in sorted(by_frame):
        frame = frames[frame_index]
        current = []
        candidates = sorted(by_frame[frame_index], key=lambda p: (-float(p["confidence"][p["observed"]].mean()), p["prediction_index"]))
        for pose in candidates:
            if any(pose["row"]["source_id"] != selected["row"]["source_id"]
                   and _distance(pose, selected, config.minimum_tracking_joints) <= config.duplicate_distance_ratio
                   for selected in current):
                pose["audit"].update(status="excluded", reason="duplicate_2d_pose")
            else:
                current.append(pose)
        if config.association == "provided_track_ids":
            ids = Counter(pose["row"].get("track_id") for pose in current)
            valid = []
            for pose in current:
                tid = pose["row"].get("track_id")
                if not tid or ids[tid] > 1:
                    pose["audit"].update(status="skipped", reason="missing_or_ambiguous_track_id")
                else:
                    valid.append(pose)
            current = valid
        if (previous_index is None or frame_index != previous_index + 1
                or frame_index in config.break_before_frames
                or frame["timestamp_seconds"] - frames[previous_index]["timestamp_seconds"] > config.maximum_frame_gap_seconds
                or (frame["source_width"], frame["source_height"]) !=
                   (frames[previous_index]["source_width"], frames[previous_index]["source_height"])):
            previous = []
        links = _links(previous, current, config)
        for j, pose in enumerate(current):
            if j in links:
                segment_id = links[j]
            else:
                segment_id = f"segment-{next_id:06d}"
                next_id += 1
            pose["segment_id"] = segment_id
            pose["audit"]["segment_id"] = segment_id
            segments.setdefault(segment_id, []).append(pose)
        previous, previous_index = current, frame_index

    ready = []
    for segment in segments.values():
        times = np.array([p["row"]["timestamp_seconds"] for p in segment])
        observed = np.stack([p["observed"] for p in segment])
        filled = np.stack([p["xy"] for p in segment])
        valid = observed.copy()
        for joint in range(17):
            indices = np.flatnonzero(observed[:, joint])
            for left, right in zip(indices, indices[1:]):
                if right > left + 1 and times[right] - times[left] <= config.maximum_joint_gap_seconds + 1e-9:
                    weight = (times[left + 1:right] - times[left]) / (times[right] - times[left])
                    filled[left + 1:right, joint] = filled[left, joint] + weight[:, None] * (filled[right, joint] - filled[left, joint])
                    valid[left + 1:right, joint] = True
        run = []
        runs = []
        for i, pose in enumerate(segment):
            if valid[i].all():
                pose["input_xy"] = filled[i]
                pose["interpolated"] = ~observed[i]
                run.append(pose)
            else:
                pose["audit"].update(status="skipped", reason="unresolved_low_confidence_joints")
                if run:
                    runs.append(run)
                run = []
        if run:
            runs.append(run)
        for index, run in enumerate(runs):
            for pose in run:
                pose["segment_id"] += f"-part-{index}"
                pose["audit"]["segment_id"] = pose["segment_id"]
            if len(run) < config.minimum_track_frames:
                for pose in run:
                    pose["audit"].update(status="skipped", reason="track_too_short")
            else:
                ready.append(run)
    return ready, audit
