from __future__ import annotations

from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

pytest.importorskip("scipy", reason="install requirements/evaluation.txt for tracking evaluation")

from football_pose.archive import PREDICTION_SCHEMA
from football_pose.artifacts import sha256_file
from football_pose.cli import app
from football_pose.configuration import ExperimentConfig, load_config
from football_pose.experiments import ExperimentRunner
from football_pose.pitch_filter import (
    PitchGeometryFrame, PitchGeometryManifest, PitchGeometryStore, PreparedPitchGeometry,
    postprocess_pitch_predictions,
)
from football_pose.pitch_locations import PLAYER_LOCATION_SCHEMA
from football_pose.tracking_config import TrackingEvaluationConfig, load_tracking_config
from football_pose.tracking_evaluation import assign_players, evaluate_frame, evaluate_locations, validate_frames
from football_pose.tracking_reference import TrackingReference, load_reference, read_dfl_window
from football_pose.tracking_reports import evaluate_report_tracking, evaluate_summary_tracking, source_frames
from football_pose.screening import comparison_rows


START = datetime(2025, 1, 1, tzinfo=timezone.utc)
FRAME = {"frame_index": 0, "timestamp_seconds": 0., "source_width": 106, "source_height": 69}


def geom(index=0, **overrides):
    return PitchGeometryFrame.model_validate({
        "frame_index": index, "homography": [100., 0, 0, 0, 100., 0, 0, 0, 1.],
        "source": "observed", "landmarks": 8, "inliers": 8, **overrides,
    })


def player(pid="a", x=20., y=30., t=0., role="player"):
    return {"person_id": pid, "team_id": "team", "role": role,
            "x_m": x, "y_m": y, "timestamp": START.timestamp() + t}


def pred(index=0, x=20., y=30., frame=0, **overrides):
    return {"prediction_index": index, "experiment_id": "experiment", "pipeline_id": "pipeline",
            "model_id": "mock", "source_video_id": "video", "source_id": f"frame{frame}",
            "person_id": f"detection{index}", "frame_index": frame, "timestamp_seconds": frame / 10.,
            "classification": "inside", "kept": True, "geometry_source": "observed",
            "landmarks": 8, "inliers": 8, "image_x_px": x, "image_y_px": y,
            "pitch_x_m": x, "pitch_y_m": y, "projection_status": "projected",
            "anchor_method": "ankles", "pose_score": .9, **overrides}


def manifest(tmp_path, count=2, source="video", frames=None):
    value = PitchGeometryManifest(
        geometry_id="geometry", source_sha256=source, checkpoint_sha256="checkpoint",
        settings={}, frame_count=count, observed_frames=count, bbox_frames=0, usable_frames=count,
        processing_seconds=.01, frames=frames or [geom(i) for i in range(count)],
    )
    path = tmp_path / "geometry.json"
    path.write_text(value.model_dump_json())
    return PreparedPitchGeometry(value.geometry_id, path, value, True)


@pytest.fixture
def config(tmp_path):
    info = tmp_path / "match.xml"
    info.write_text('<Match><General MatchId="match"/><Environment PitchX="105" PitchY="68"/>'
                    '<Team TeamId="team"><Player PersonId="a"/><Player PersonId="b"/>'
                    '<Trainer PersonId="coach"/></Team><Referee PersonId="official"/></Match>')
    positions = tmp_path / "positions.xml"
    def frames(pid, role="team", x=-32.5, y=-4.):
        samples = ''.join(f'<Frame N="{i}" T="{(START + timedelta(seconds=i / 25)).isoformat()}" '
                          f'X="{x}" Y="{y}" M="1"/>' for i in range(26))
        return f'<FrameSet MatchId="match" GameSection="firstHalf" TeamId="{role}" PersonId="{pid}">{samples}</FrameSet>'
    positions.write_text('<Positions><PitchSize X="105" Y="68"/>' + frames("a") +
                         frames("b", x=-12.5) + frames("ball", "BALL") + '</Positions>')
    return TrackingEvaluationConfig(enabled=True, positions=positions, match_information=info,
                                    game_section="firstHalf", video_start_utc=START, x_direction=1,
                                    y_direction=1, expected_player_count=2, cache_root=tmp_path / "cache")


def test_streaming_import_ignores_ball_and_converts_coordinates(config):
    rows, metadata = read_dfl_window(config, START.timestamp(), START.timestamp() + .04)
    assert len(rows) == 4 and {row["person_id"] for row in rows} == {"a", "b"}
    assert rows[0]["x_m"] == 20 and rows[0]["y_m"] == 30
    assert metadata == {"match_id": "match", "length_m": 105., "width_m": 68.}
    flipped, _ = read_dfl_window(config.model_copy(update={"x_direction": -1, "y_direction": -1}),
                                START.timestamp(), START.timestamp())
    assert (flipped[0]["x_m"], flipped[0]["y_m"]) == (85., 38.)
    cached = load_reference(config, START.timestamp(), START.timestamp() + .1)
    assert cached.at(START.timestamp() + .02, .12)[0][0]["x_m"] == 20.
    assert load_reference(config, START.timestamp(), START.timestamp() + .1).provenance == cached.provenance


@pytest.mark.parametrize("old,new,match", [
    ('MatchId="match"', 'MatchId="wrong"', "different matches"),
    ('PersonId="a"', 'PersonId="unknown"', "absent"),
    ('PitchSize X="105"', 'PitchSize X="110"', "dimensions"),
    ('GameSection="firstHalf"', 'GameSection="secondHalf"', "No DFL"),
])
def test_reference_identity_and_schema_checks(config, old, new, match):
    config.positions.write_text(config.positions.read_text().replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_reference(config, START.timestamp(), START.timestamp() + .1)


def test_official_references_and_collision_checks(config, tmp_path):
    path = tmp_path / "officials.csv"
    path.write_text("timestamp_utc,person_id,role,pitch_x_m,pitch_y_m\n"
                    f"{START.isoformat()},ref,referee,50,30\n")
    config.non_player_positions = path
    reference = load_reference(config, START.timestamp(), START.timestamp() + .1)
    assert reference.at(START.timestamp(), .12)[1][0]["person_id"] == "ref"
    path.write_text(path.read_text().replace(",ref,", ",a,"))
    with pytest.raises(ValueError, match="collides"):
        load_reference(config, START.timestamp(), START.timestamp() + .1)


def test_interpolation_gap_substitution_and_duplicate_timestamp():
    reference = TrackingReference.from_rows([player(t=0), player(x=22, t=.04),
                                              player("sub", t=.5), player("sub", t=.54)], {})
    players, _, missing = reference.at(START.timestamp() + .02, .12)
    assert not missing and len(players) == 1 and players[0]["x_m"] == pytest.approx(21)
    assert reference.at(START.timestamp() + .2, .12)[2]
    reference = TrackingReference.from_rows([player(), player(t=1), player("b", t=.5)], {})
    assert reference.at(START.timestamp() + .5, .12)[2]  # one track's gap invalidates frame
    with pytest.raises(ValueError, match="Duplicate"):
        TrackingReference.from_rows([player(), player()], {})


def test_assignment_maximises_matches_before_distance():
    # Greedy would give p0 to r0 and strand r1, although both can be matched.
    pairs = assign_players([(1, 0), (-1.5, 0)], [(0, 0), (2, 0)], 2.)
    assert {(p, r) for p, r, _ in pairs} == {(0, 1), (1, 0)}
    assert assign_players([], [(1, 1)], 2.) == []


def test_tracking_edge_dropouts_exclude_incomplete_frames():
    rows = [player(t=0), player(t=.04), player(t=.08), player("b", t=.04)]
    reference = TrackingReference.from_rows(rows, {})
    assert reference.at(START.timestamp(), .12, 2)[2]
    assert not reference.at(START.timestamp() + .04, .12, 2)[2]
    assert reference.at(START.timestamp() + .08, .12, 2)[2]
    # A substitution with a complete replacement keeps the reference usable.
    reference = TrackingReference.from_rows(rows + [player("replacement", t=.08)], {})
    assert not reference.at(START.timestamp() + .08, .12, 2)[2]


def test_known_official_cannot_be_credited_as_nearby_player(config):
    result = evaluate_frame([pred(x=21.5)], [player()], [player("ref", x=21.5, role="referee")],
                            FRAME, geom(), config)
    assert result["frame"]["correctly_predicted_players"] == 0
    assert result["frame"]["missed_players"] == result["frame"]["ignored_non_players"] == 1


def test_boundary_reference_population_does_not_depend_on_predictions(config):
    players = [player(x=1), player("b", x=40)]
    for predictions in ([], [pred(x=1)]):
        result = evaluate_frame(predictions, players, [], FRAME, geom(), config)
        assert result["frame"]["correctly_predicted_players"] + result["frame"]["missed_players"] == 1
        assert result["frame"]["ignored_boundary_players"] == 1


def test_tolerance_one_to_one_and_false_positives(config):
    result = evaluate_frame([pred(x=21.9), pred(1, x=21.8), pred(2, x=60)],
                            [player(), player("b", x=40)], [], FRAME, geom(), config)
    assert [result["frame"][key] for key in ("correctly_predicted_players", "missed_players", "hallucinations")] == [1, 1, 2]
    assert sum(row["status"] == "correct" for row in result["predictions"]) == 1
    strict = evaluate_frame([pred(x=21.9)], [player()], [], FRAME, geom(),
                            config.model_copy(update={"match_distance_m": 1.}))
    assert strict["frame"]["missed_players"] == strict["frame"]["hallucinations"] == 1


def test_boundary_exclusion_match_first_and_officials(config):
    predictions = [pred(x=-.5, y=10, classification="outside", kept=False),
                   pred(1, x=50, y=1), pred(2, x=80, y=-1), pred(3, x=-10),
                   pred(4, x=50, y=30)]
    players = [player(x=.5, y=10), player("b", x=1, y=50), player("c", x=60)]
    result = evaluate_frame(predictions, players, [player("ref", x=50, role="referee")], FRAME, geom(), config)
    counts = result["frame"]
    assert counts["matched_boundary_players"] == 1  # outside prediction rescued by tolerance
    assert counts["correctly_predicted_players"] == 0
    assert counts["ignored_boundary_predictions"] == 3 and counts["ignored_boundary_players"] == 2
    assert counts["ignored_outside_predictions"] == counts["ignored_non_players"] == counts["missed_players"] == 1
    assert counts["hallucinations"] == 0


@pytest.mark.parametrize("geometry,missing,status", [
    (geom(homography=None, source="unavailable"), False, "no_pitch_geometry"),
    (geom(source="fallback"), False, "fallback_geometry_excluded"),
    (geom(homography=[0.] * 9), False, "invalid_pitch_geometry"),
    (geom(), True, "tracking_unavailable_or_gap"),
])
def test_uncertain_frames_are_not_zero_accuracy(config, geometry, missing, status):
    result = evaluate_frame([pred()], [player()], [], FRAME, geometry, config, tracking_missing=missing)
    assert result["frame"]["status"] == status
    assert result["frame"]["missed_players"] == result["frame"]["hallucinations"] == 0
    assert result["predictions"][0]["status"] == "not_evaluable"


def test_out_of_view_duplicates_and_unreliable_anchors(config):
    frame = {**FRAME, "source_width": 30}
    result = evaluate_frame([pred(classification="duplicate"), pred(1, anchor_method="keypoint_centroid")],
                            [player(), player("b", x=40), player("c", x=-5)], [], frame, geom(), config)
    for key in ("out_of_view_players", "outside_pitch_players", "excluded_duplicates", "unevaluable_predictions", "missed_players"):
        assert result["frame"][key] == 1
    assert result["frame"]["hallucinations"] == 0


def test_full_frame_clock_required_and_zero_predictions_count_as_missed(tmp_path, config):
    geometry = manifest(tmp_path)
    frames = [{**FRAME, "frame_index": i, "timestamp_seconds": i / 10} for i in range(2)]
    with pytest.raises(ValueError, match="every geometry frame"):
        validate_frames(frames[:1], geometry.manifest)
    assert validate_frames(frames + frames, geometry.manifest) == frames  # tile fanout
    parquet = tmp_path / "locations.parquet"
    pq.write_table(pa.Table.from_pylist([pred()], schema=PLAYER_LOCATION_SCHEMA), parquet)
    reference = load_reference(config, START.timestamp(), START.timestamp() + .1)
    def run():
        return evaluate_locations(player_locations=parquet, geometry_path=geometry.path, frames=frames,
                                  reference=reference, config=config, output_root=tmp_path / "evaluation")
    result = run()
    assert result["counts"]["correctly_predicted_players"] == 1
    assert result["counts"]["missed_players"] == 3  # second frame has NO predictions
    assert result["recall"] == .25 and result["precision"] == 1.
    assert result["evaluated_frames"] == 2 and not result["non_player_reference_available"]
    assert run()["cache_hit"]
    Path(result["outputs"]["players"]).unlink()
    assert not run()["cache_hit"]  # incomplete output set must regenerate
    pq.write_table(pa.Table.from_pylist([], schema=PLAYER_LOCATION_SCHEMA), parquet)
    empty = run()
    assert empty["counts"]["missed_players"] == 4 and empty["precision"] is None
    assert empty["counts"]["hallucinations"] == 0


def test_source_and_timestamp_mismatch_rejected(tmp_path, config):
    geometry = manifest(tmp_path, count=1)
    reference = load_reference(config, START.timestamp(), START.timestamp())
    path = tmp_path / "bad.parquet"
    for bad, message in [(pred(source_video_id="other"), "different source"),
                         (pred(timestamp_seconds=float("nan")), "timestamps/frames")]:
        pq.write_table(pa.Table.from_pylist([bad], schema=PLAYER_LOCATION_SCHEMA), path)
        with pytest.raises(ValueError, match=message):
            evaluate_locations(player_locations=path, geometry_path=geometry.path, frames=[FRAME],
                               reference=reference, config=config, output_root=tmp_path / "eval")


def saved_report(tmp_path, config):
    geometry = manifest(tmp_path)
    raw = tmp_path / "raw.parquet"
    row = {**pred(), "coordinate_space": "original_frame", "source_bbox": [15., 20., 25., 30.],
           "keypoints": [{"x": 20., "y": 30., "confidence": .9, "visibility": None}] * 17,
           "inference_time_ms": 1.}
    pq.write_table(pa.Table.from_pylist([row], schema=PREDICTION_SCHEMA), raw)
    experiment = ExperimentConfig(name="test", input="not-needed.mp4", pitch_filter={
        "enabled": True, "checkpoint": "not-needed.pt"})
    decisions = postprocess_pitch_predictions(prediction_parquet=raw, geometry=geometry,
                                              config=experiment.pitch_filter, output_root=tmp_path / "filter")
    clock = tmp_path / "clock.jsonl"
    clock.write_text('\n'.join(json.dumps({**FRAME, "frame_index": i, "timestamp_seconds": i / 10}) for i in range(2)))
    config.frames_jsonl = clock
    return {"configuration": experiment.model_dump(mode="json"), "pitch_filter": {"geometry": str(geometry.path)},
            "jobs": [{"job_id": "job", "model_id": "mock", "status": "COMPLETE",
                      "outputs": {"parquet": str(raw), "pitch_decisions": str(decisions.decisions_parquet)}}]}


def test_saved_report_cli_no_video_or_inference_and_failed_jobs_are_blank(tmp_path, config):
    summary = saved_report(tmp_path, config)
    report = tmp_path / "summary.json"
    report.write_text(json.dumps(summary))
    settings = tmp_path / "settings.yaml"
    settings.write_text(json.dumps({"tracking_evaluation": config.model_dump(mode="json")}))
    result = CliRunner().invoke(app, ["evaluate-tracking", str(report), "--config", str(settings),
                                    "--output-root", str(tmp_path / "evaluated")])
    assert result.exit_code == 0, result.output
    comparison = next((tmp_path / "evaluated").glob("report-*/comparison.csv"))
    rows = list(csv.DictReader(comparison.open()))
    assert rows[0]["correctly_predicted_players"] == "1" and rows[0]["missed_players"] == "3"
    summary["jobs"].append({"job_id": "failed", "model_id": "openpose", "status": "FAILED"})
    report.write_text(json.dumps(summary))
    index = evaluate_report_tracking(report, config, tmp_path / "evaluated")
    evaluation = json.loads(index.read_text())
    assert not evaluation["success"]
    assert evaluation["comparison"][1]["status"] == "SKIPPED"
    assert evaluation["comparison"][1]["missed_players"] is None


def test_config_disabled_by_default_and_alignment_explicit(tmp_path, config):
    assert not ExperimentConfig(name="test", input="x").tracking_evaluation.enabled
    with pytest.raises(ValueError, match="positions"):
        TrackingEvaluationConfig(enabled=True)
    with pytest.raises(ValueError, match="timezone"):
        TrackingEvaluationConfig(video_start_utc="2025-01-01T00:00:00")
    with pytest.raises(ValueError, match="pitch_filter.enabled"):
        ExperimentConfig(name="test", input="x", tracking_evaluation=config)
    settings = tmp_path / "config.yaml"
    settings.write_text(json.dumps({"name": "test", "input": "unused", "tracking_evaluation": {
        "positions": "positions.xml", "match_information": "match.xml", "cache_root": "local-cache"}}))
    assert load_config(settings, check_paths=False).tracking_evaluation.positions == config.positions
    assert load_tracking_config(settings).cache_root == tmp_path / "local-cache"


def test_pipeline_calls_evaluation_after_inference_and_reuses_jobs(tmp_path, tiny_video, config, monkeypatch):
    checkpoint = tmp_path / "pitch.pt"
    checkpoint.write_bytes(b"test")
    geometry = manifest(tmp_path, count=6, source=sha256_file(tiny_video))
    monkeypatch.setattr(PitchGeometryStore, "prepare", lambda *args, **kwargs: geometry)
    experiment = ExperimentConfig.model_validate({
        "name": "tracking-e2e", "input": str(tiny_video), "output_dir": str(tmp_path / "output"),
        "cache": {"root": str(tmp_path / "artifacts")},
        "pitch_filter": {"enabled": True, "checkpoint": checkpoint},
        "tracking_evaluation": config,
        "models": [{"id": "mock", "command": ["{python}", str(Path(__file__).parents[1] / "runners/mock/run.py")]}],
    })
    first = ExperimentRunner(experiment).run()
    assert first["success"]
    evaluation = first["tracking_evaluation"]["jobs"][0]
    assert evaluation["status"] == "COMPLETE" and evaluation["evaluated_frames"] == 6
    experiment.tracking_evaluation.match_distance_m = 3.
    second = ExperimentRunner(experiment).run()
    assert second["success"] and second["jobs"][0]["attempts"] == 1
    assert first["jobs"][0]["job_id"] == second["jobs"][0]["job_id"]
    assert second["tracking_evaluation"]["jobs"][0]["outputs"] != evaluation["outputs"]


def test_full_clock_recovered_when_crop_metadata_omits_frames(tmp_path, tiny_video, config):
    geometry = manifest(tmp_path, count=6, source=sha256_file(tiny_video))
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "frames.jsonl").write_text(json.dumps(FRAME))  # incomplete crop output
    summary = {"artifact": str(artifact), "configuration": {"input": str(tiny_video)}}
    rows = source_frames(summary, geometry.manifest, config)
    assert len(rows) == 6 and rows[-1]["timestamp_seconds"] == .5
    summary["configuration"]["input"] = "no-longer-mounted.mp4"
    assert source_frames(summary, geometry.manifest, config) == rows  # cached full clock


def test_missing_geometry_fails_evaluation_without_changing_job_status(tmp_path, config):
    summary = {"jobs": [{"job_id": "job", "model_id": "mock", "status": "COMPLETE"}]}
    result = evaluate_summary_tracking(summary, config, tmp_path)
    assert result["status"] == "FAILED" and result["jobs"][0]["status"] == "FAILED"
    assert summary["jobs"][0]["status"] == "COMPLETE"


def test_screening_includes_tracking_counts_and_keeps_failures_blank():
    summary = {"jobs": [{"model_id": "mock", "status": "COMPLETE"}], "tracking_evaluation": {
        "jobs": [{"model_id": "mock", "status": "COMPLETE", "evaluated_frames": 2,
                  "counts": {"correctly_predicted_players": 3, "missed_players": 1, "hallucinations": 2}}]}}
    report = {"model_ids": ["mock"], "source_frame_count": 2,
              "conditions": [{"method": "baseline", "status": "COMPLETE", "summary": summary}]}
    row = comparison_rows(report)[0]
    assert (row["correctly_predicted_players"], row["missed_players"], row["hallucinations"]) == (3, 1, 2)
    summary["tracking_evaluation"]["jobs"][0]["status"] = "FAILED"
    assert comparison_rows(report)[0]["missed_players"] is None
