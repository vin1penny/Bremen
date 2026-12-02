"""One-to-one player-presence evaluation with explicit boundary/official exclusions."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from football_pose.artifacts import sha256_file, stable_hash
from football_pose.jobs import atomic_write_json
from football_pose.pitch_filter import PitchGeometryFrame, PitchGeometryManifest, PITCH_LENGTH_CM, PITCH_WIDTH_CM
from football_pose.tracking_config import TrackingEvaluationConfig
from football_pose.tracking_reference import TrackingReference


COUNTS = (
    "correctly_predicted_players", "missed_players", "hallucinations",
    "ignored_boundary_predictions", "ignored_boundary_players", "ignored_non_players",
    "matched_boundary_players",
    "ignored_outside_predictions", "excluded_duplicates", "unevaluable_predictions",
    "out_of_view_players", "outside_pitch_players",
)
PREDICTION_FIELDS = (
    "frame_index", "prediction_index", "source_id", "person_id", "status", "reason",
    "tracking_person_id", "distance_m", "pitch_x_m", "pitch_y_m", "anchor_method",
)
PLAYER_FIELDS = (
    "frame_index", "tracking_person_id", "team_id", "status", "reason",
    "matched_prediction_index", "pitch_x_m", "pitch_y_m",
)
FRAME_FIELDS = ("frame_index", "timestamp_seconds", "tracking_timestamp_utc", "status", *COUNTS)


def assign_players(predictions: list[tuple[float, float]], players: list[tuple[float, float]],
                   radius: float | list[float]) -> list[tuple[int, int, float]]:
    """Maximise the number of gated matches, then minimise their total distance.

    Rows are reference players (usually <=22); dummy columns explicitly allow
    unmatched players. Forbidden edges never displace an otherwise valid match.
    """
    if not predictions or not players:
        return []
    from scipy.optimize import linear_sum_assignment

    distances = np.linalg.norm(np.asarray(players)[:, None, :] - np.asarray(predictions)[None, :, :], axis=2)
    radii = np.broadcast_to(np.asarray(radius), (len(players),))[:, None]
    allowed = distances <= radii
    penalty = (len(players) + 1) * (float(radii.max()) + 1)
    costs = np.full((len(players), len(predictions) + len(players)), penalty)
    costs[:, :len(predictions)] = np.where(allowed, distances, penalty * 2)
    rows, columns = linear_sum_assignment(costs)
    return [(int(column), int(row), float(distances[row, column])) for row, column in zip(rows, columns)
            if column < len(predictions) and allowed[row, column]]


def _inside(x: float, y: float, length: float, width: float, margin: float = 0) -> bool:
    return -margin <= x <= length + margin and -margin <= y <= width + margin


def _boundary(x: float, y: float, length: float, width: float, margin: float) -> bool:
    return _inside(x, y, length, width, margin) and min(x, y, length - x, width - y) <= margin


def _in_view(x: float, y: float, inverse: np.ndarray, frame: dict) -> bool:
    point = inverse @ [100 * x, 100 * y, 1]
    if not np.isfinite(point).all() or abs(point[2]) < 1e-12:
        return False
    px, py = point[:2] / point[2]
    return 0 <= px < frame["source_width"] and 0 <= py < frame["source_height"]


def evaluate_frame(predictions: list[dict], players: list[dict], non_players: list[dict],
                   frame: dict, geometry: PitchGeometryFrame | None,
                   config: TrackingEvaluationConfig, *, tracking_missing: bool = False,
                   length_m: float = 105., width_m: float = 68.) -> dict:
    counts = dict.fromkeys(COUNTS, 0)
    result = {"frame": {"frame_index": frame["frame_index"], "timestamp_seconds": frame["timestamp_seconds"],
                        "status": "assessed", **counts}, "predictions": [], "players": []}
    reason = None
    inverse = None
    if tracking_missing:
        reason = "tracking_unavailable_or_gap"
    elif geometry is None or geometry.homography is None:
        reason = "no_pitch_geometry"
    elif geometry.source == "fallback" and not config.allow_fallback_geometry:
        reason = "fallback_geometry_excluded"
    else:
        try:
            inverse = np.linalg.inv(np.asarray(geometry.homography).reshape(3, 3))
            if not np.isfinite(inverse).all():
                reason = "invalid_pitch_geometry"
        except np.linalg.LinAlgError:
            reason = "invalid_pitch_geometry"

    for row in predictions:
        result["predictions"].append({
            **{key: row.get(key) for key in PREDICTION_FIELDS}, "status": "pending", "reason": None,
            "tracking_person_id": None, "distance_m": None,
        })
    for row in players:
        result["players"].append({"frame_index": frame["frame_index"], "tracking_person_id": row["person_id"],
                                  "team_id": row["team_id"], "status": "pending", "reason": None,
                                  "matched_prediction_index": None, "pitch_x_m": row["x_m"], "pitch_y_m": row["y_m"]})
    if reason is not None:
        result["frame"]["status"] = reason
        result["frame"]["unevaluable_predictions"] = len(predictions)
        for row in result["predictions"] + result["players"]:
            row.update(status="not_evaluable", reason=reason)
        return result

    eligible_players = []
    for index, row in enumerate(result["players"]):
        x, y = row["pitch_x_m"], row["pitch_y_m"]
        if not _inside(x, y, length_m, width_m):
            row.update(status="ignored", reason="outside_pitch")
            counts["outside_pitch_players"] += 1
        elif not _in_view(x, y, inverse, frame):
            row.update(status="ignored", reason="out_of_view")
            counts["out_of_view_players"] += 1
        else:
            eligible_players.append(index)

    eligible_predictions = []
    for index, (source, row) in enumerate(zip(predictions, result["predictions"])):
        x, y = row["pitch_x_m"], row["pitch_y_m"]
        if source.get("classification") == "duplicate":
            row.update(status="ignored", reason="upstream_duplicate")
            counts["excluded_duplicates"] += 1
        elif (source.get("projection_status") != "projected" or x is None or y is None
              or not math.isfinite(x) or not math.isfinite(y)
              or source.get("anchor_method") not in {"ankles", "ankle", "bbox_bottom_center"}):
            row.update(status="not_evaluable", reason="unreliable_ground_anchor_or_projection")
            counts["unevaluable_predictions"] += 1
        elif not _inside(x, y, length_m, width_m, config.boundary_ignore_margin_m):
            row.update(status="ignored", reason="outside_pitch")
            counts["ignored_outside_predictions"] += 1
        else:
            eligible_predictions.append(index)

    matches = assign_players(
        [(result["predictions"][i]["pitch_x_m"], result["predictions"][i]["pitch_y_m"]) for i in eligible_predictions],
        [(result["players"][i]["pitch_x_m"], result["players"][i]["pitch_y_m"]) for i in eligible_players]
        + [(row["x_m"], row["y_m"]) for row in non_players],
        [config.match_distance_m] * len(eligible_players) + [config.non_player_distance_m] * len(non_players),
    )
    for pi, ti, distance in matches:
        prediction = result["predictions"][eligible_predictions[pi]]
        if ti >= len(eligible_players):
            prediction.update(status="ignored", reason="non_player_reference",
                              tracking_person_id=non_players[ti - len(eligible_players)]["person_id"], distance_m=distance)
            counts["ignored_non_players"] += 1
            continue
        player = result["players"][eligible_players[ti]]
        if _boundary(player["pitch_x_m"], player["pitch_y_m"], length_m, width_m, config.boundary_ignore_margin_m):
            prediction.update(status="ignored", reason="matched_boundary_player",
                              tracking_person_id=player["tracking_person_id"], distance_m=distance)
            player.update(status="ignored", reason="matched_boundary_player", matched_prediction_index=prediction["prediction_index"])
            counts["matched_boundary_players"] += 1
            counts["ignored_boundary_players"] += 1
            counts["ignored_boundary_predictions"] += 1
            continue
        prediction.update(status="correct", reason="tracking_match", tracking_person_id=player["tracking_person_id"], distance_m=distance)
        player.update(status="matched", reason="tracking_match", matched_prediction_index=prediction["prediction_index"])
        counts["correctly_predicted_players"] += 1

    for row in result["predictions"]:
        if row["status"] != "pending":
            continue
        x, y = row["pitch_x_m"], row["pitch_y_m"]
        if any(math.hypot(x - official["x_m"], y - official["y_m"]) <= config.non_player_distance_m
               for official in non_players):
            row.update(status="ignored", reason="non_player_reference")
            counts["ignored_non_players"] += 1
        elif _boundary(x, y, length_m, width_m, config.boundary_ignore_margin_m):
            row.update(status="ignored", reason="pitch_boundary_uncertainty")
            counts["ignored_boundary_predictions"] += 1
        else:
            row.update(status="hallucination", reason="no_player_within_tolerance")
            counts["hallucinations"] += 1
    for row in result["players"]:
        if row["status"] != "pending":
            continue
        if _boundary(row["pitch_x_m"], row["pitch_y_m"], length_m, width_m, config.boundary_ignore_margin_m):
            row.update(status="ignored", reason="pitch_boundary_uncertainty")
            counts["ignored_boundary_players"] += 1
        else:
            row.update(status="missed", reason="no_prediction_within_tolerance")
            counts["missed_players"] += 1
    result["frame"].update(counts)
    return result


def validate_frames(rows: list[dict], geometry: PitchGeometryManifest) -> list[dict]:
    if not rows:
        raise ValueError("Evaluation requires a full source-frame clock, including empty prediction frames")
    by_index = {}
    for row in rows:
        clean = {"frame_index": int(row["frame_index"]), "timestamp_seconds": float(row["timestamp_seconds"]),
                 "source_width": int(row["source_width"]), "source_height": int(row["source_height"])}
        if (clean["frame_index"] < 0 or clean["source_width"] <= 0 or clean["source_height"] <= 0
                or not math.isfinite(clean["timestamp_seconds"]) or clean["timestamp_seconds"] < 0):
            raise ValueError("Invalid source-frame clock entry")
        if clean["frame_index"] in by_index and by_index[clean["frame_index"]] != clean:
            raise ValueError("Conflicting timestamps/dimensions for one source frame")
        by_index[clean["frame_index"]] = clean
    if len({frame.frame_index for frame in geometry.frames}) != len(geometry.frames):
        raise ValueError("Pitch geometry contains duplicate frame indices")
    if (set(by_index) != set(range(geometry.frame_count))
            or set(by_index) != {frame.frame_index for frame in geometry.frames}):
        raise ValueError("Source-frame clock must cover every geometry frame; cropped-only clocks are insufficient")
    ordered = [by_index[index] for index in sorted(by_index)]
    if any(b["timestamp_seconds"] <= a["timestamp_seconds"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Source-frame timestamps must strictly increase")
    return ordered


def evaluate_locations(*, player_locations: Path, geometry_path: Path, frames: list[dict],
                       reference: TrackingReference, config: TrackingEvaluationConfig,
                       output_root: Path) -> dict[str, Any]:
    started = time.perf_counter()
    geometry = PitchGeometryManifest.model_validate_json(geometry_path.read_text())
    frames = validate_frames(frames, geometry)
    size = (reference.metadata["length_m"], reference.metadata["width_m"])
    if size != (PITCH_LENGTH_CM / 100, PITCH_WIDTH_CM / 100):
        raise ValueError("Reference pitch size does not match the pitch homography template")
    provenance = {
        "schema": "football-pose-tracking-evaluation-v1", "player_locations_sha256": sha256_file(player_locations),
        "geometry_sha256": sha256_file(geometry_path), "frames_sha256": stable_hash(frames),
        "tracking": reference.provenance, "settings": config.model_dump(mode="json"),
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    directory = output_root / stable_hash(provenance)[:20]
    paths = {"predictions": directory / "prediction-matches.csv", "players": directory / "player-matches.csv",
             "frames": directory / "frame-metrics.csv", "summary": directory / "summary.json"}
    if all(path.is_file() for path in paths.values()):
        cached = json.loads(paths["summary"].read_text())
        return {**cached, "cache_hit": True, "wall_seconds": time.perf_counter() - started}
    frame_lookup = {row["frame_index"]: row for row in frames}
    predictions_by_frame = defaultdict(list)
    identities, sources = set(), set()
    for batch in pq.ParquetFile(player_locations).iter_batches():
        for row in batch.to_pylist():
            if row["prediction_index"] in identities:
                raise ValueError("Duplicate prediction_index in player-location export")
            identities.add(row["prediction_index"])
            sources.add((row.get("model_id"), row.get("experiment_id"), row.get("source_video_id")))
            frame = frame_lookup.get(row["frame_index"])
            if (frame is None or not math.isfinite(row["timestamp_seconds"])
                    or abs(row["timestamp_seconds"] - frame["timestamp_seconds"]) > 1e-5):
                raise ValueError("Prediction timestamps/frames differ from the source-frame clock")
            predictions_by_frame[row["frame_index"]].append(row)
    if len(sources) > 1:
        raise ValueError("Evaluate one model/experiment/source at a time")
    # Source hashes are shortened to 16 characters by ExperimentRunner.
    if sources and next(iter(sources))[2] not in {geometry.source_sha256, geometry.source_sha256[:16]}:
        raise ValueError("Predictions and pitch geometry have different source identities")
    geometry_frames = {frame.frame_index: frame for frame in geometry.frames}
    total, states = Counter(), Counter()
    distances = []
    directory.mkdir(parents=True, exist_ok=True)
    paths["summary"].unlink(missing_ok=True)
    temporary = {name: path.with_name(f".{path.name}.tmp-{uuid4().hex}")
                 for name, path in paths.items() if name != "summary"}
    try:
        with ExitStack() as stack:
            writers = {}
            for name, fields in (("predictions", PREDICTION_FIELDS), ("players", PLAYER_FIELDS), ("frames", FRAME_FIELDS)):
                writer = csv.DictWriter(stack.enter_context(temporary[name].open("w", newline="")), fieldnames=fields)
                writer.writeheader()
                writers[name] = writer
            for frame in frames:
                timestamp = config.video_start_utc.timestamp() + frame["timestamp_seconds"] * config.time_scale
                players, officials, missing = reference.at(timestamp, config.max_interpolation_gap_seconds,
                                                          config.expected_player_count)
                evaluated = evaluate_frame(predictions_by_frame.get(frame["frame_index"], []), players, officials,
                                           frame, geometry_frames[frame["frame_index"]], config,
                                           tracking_missing=missing, length_m=size[0], width_m=size[1])
                evaluated["frame"]["tracking_timestamp_utc"] = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
                total.update({key: evaluated["frame"][key] for key in COUNTS})
                states[evaluated["frame"]["status"]] += 1
                distances.extend(row["distance_m"] for row in evaluated["predictions"] if row["status"] == "correct")
                writers["predictions"].writerows(evaluated["predictions"])
                writers["players"].writerows(evaluated["players"])
                writers["frames"].writerow(evaluated["frame"])
        for name, path in temporary.items():
            os.replace(path, paths[name])
        correct, missed, hallucinations = (total[key] for key in COUNTS[:3])
        summary = {
            "status": "COMPLETE" if states["assessed"] else "NO_EVALUABLE_FRAMES",
            "counts": {key: total[key] for key in COUNTS}, "frame_status_counts": dict(states),
            "total_frames": len(frames), "evaluated_frames": states["assessed"],
            "precision": correct / (correct + hallucinations) if correct + hallucinations else None,
            "recall": correct / (correct + missed) if correct + missed else None,
            "hallucination_rate": hallucinations / (correct + hallucinations) if correct + hallucinations else None,
            "median_match_distance_m": float(np.median(distances)) if distances else None,
            "non_player_reference_available": any(samples[0]["role"] != "player" for samples in reference.tracks.values()),
            "meaning": {
                "counts": "player-frame/prediction-frame occurrences, not unique people across the clip",
                "correct": "one-to-one positional tracking match, not correctness of body joints",
                "hallucinations": "unmatched interior predictions after explicit exclusions; untracked on-field officials may remain",
                "boundary": "boundary reference players are excluded from primary counts whether matched or missed; matches reported separately",
                "tracking_coverage": "frames require the configured active-player count, including goalkeepers and out-of-view players",
                "visibility": "ground anchor within camera footprint; occlusion is not annotated",
            },
            "outputs": {name: str(path) for name, path in paths.items()}, "provenance": provenance,
            "cache_hit": False, "wall_seconds": time.perf_counter() - started,
        }
        atomic_write_json(paths["summary"], summary)
        return summary
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
