from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

pytest.importorskip("scipy", reason="install requirements/lifting.txt")

from football_pose.archive import PREDICTION_SCHEMA
from football_pose.artifacts import sha256_file
from football_pose.cli import app
from football_pose.configuration import ExperimentConfig, load_config
from football_pose.experiments import ExperimentRunner
from football_pose.lifting import lift_archive, lift_report, lift_summary
from football_pose.lifting_backend import H36M_JOINTS, VideoPoseLifter, normalize_coordinates, torch_device
from football_pose.lifting_config import PoseLiftingConfig, load_lifting_config
from football_pose.lifting_tracks import frame_metadata, prepare_tracks
from football_pose.screening import comparison_rows


SKELETON = np.array([[0, 0], [-2, -2], [2, -2], [-4, 0], [4, 0], [-10, 10], [10, 10],
                     [-15, 25], [15, 25], [-20, 40], [20, 40], [-7, 40], [7, 40],
                     [-7, 65], [7, 65], [-7, 90], [7, 90]], dtype=float)


def row(frame, person="a", x=100., y=50., **updates):
    xy = SKELETON + [x, y]
    return {"experiment_id": "exp", "pipeline_id": "pipe", "model_id": "model", "source_video_id": "video",
            "source_id": f"frame-{frame}", "frame_index": frame, "timestamp_seconds": frame / 25,
            "person_id": person, "crop_id": None, "track_id": None, "person_score": .9,
            "source_bbox": [x - 20, y - 2, x + 20, y + 90], "coordinate_space": "original_frame",
            "inference_time_ms": 1., "keypoints": [{"x": a, "y": b, "confidence": .9, "visibility": None} for a, b in xy],
            **updates}


@pytest.fixture
def config(tmp_path):
    checkpoint = tmp_path / "test-model.bin"
    checkpoint.write_bytes(b"fake backend fixture, never loaded as trained weights")
    return PoseLiftingConfig(enabled=True, checkpoint=checkpoint, checkpoint_sha256=sha256_file(checkpoint),
                             image_width=640, image_height=480)


class FakeBackend:
    def predict(self, xy, times, width, height):
        xyz = np.zeros((len(times), 17, 3))
        xyz[:, :, :2] = xy / 100
        xyz -= xyz[:, :1]
        return xyz, np.full(len(times), .5)


def prepare(rows, config, decisions=None, on_pitch=False):
    frames = frame_metadata({}, rows, config)
    return prepare_tracks(rows, frames, config, decisions, on_pitch=on_pitch)


def archive(tmp_path, rows):
    path = tmp_path / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path)
    return path


def test_multi_person_association_ignores_per_frame_ordinals(config):
    rows = [row(0, "p0", x=100), row(0, "p1", x=400),
            row(1, "p0", x=401), row(1, "p1", x=101),
            row(2, "p0", x=102), row(2, "p1", x=402)]
    segments, audit = prepare(rows, config)
    assert len(segments) == 2
    assert [p["row"]["person_id"] for p in segments[0]] == ["p0", "p1", "p0"]
    assert [p["prediction_index"] for p in segments[0]] == [0, 3, 4]
    assert len(audit) == len(rows)


@pytest.mark.parametrize("gap,cut", [(True, False), (False, True)])
def test_missing_frame_and_explicit_cut_break_tracks(config, gap, cut):
    indices = [0, 1, 2, 4, 5, 6] if gap else list(range(6))
    config.break_before_frames = [3] if cut else []
    segments, _ = prepare([row(i) for i in indices], config)
    assert len(segments) == 2 and all(len(segment) == 3 for segment in segments)


def test_ambiguous_crossing_breaks_association(config):
    config.minimum_track_frames = 1
    rows = [row(0, "a", x=100), row(0, "b", x=120), row(1, "c", x=109), row(1, "d", x=111)]
    segments, audit = prepare(rows, config)
    assert len(segments) == 4 and all(a["status"] != "excluded" for a in audit)
    assert all(len(segment) == 1 for segment in segments)


def test_bounded_joint_interpolation_and_no_edge_extrapolation(config):
    rows = [row(i) for i in range(5)]
    rows[2]["keypoints"][9]["confidence"] = 0
    rows[2]["keypoints"][9]["x"] = 0
    segments, _ = prepare(rows, config)
    assert len(segments) == 1 and len(segments[0]) == 5
    missing = segments[0][2]
    assert not missing["observed"][9] and missing["interpolated"][9]
    assert missing["input_xy"][9, 0] == 80.
    rows[0]["keypoints"][9]["confidence"] = 0
    _, audit = prepare(rows, config)
    assert audit[0]["reason"] == "unresolved_low_confidence_joints"
    config.maximum_joint_gap_seconds = .04
    segments, audit = prepare(rows, config)
    assert not segments
    assert audit[2]["reason"] == "unresolved_low_confidence_joints"


def test_no_lifting_from_all_low_confidence_or_degenerate_pose(config):
    rows = [row(i) for i in range(3)]
    for r in rows:
        for p in r["keypoints"]:
            p["confidence"] = 0
    segments, audit = prepare(rows, config)
    assert not segments and all(a["reason"] == "insufficient_2d_support_for_tracking" for a in audit)


def test_provided_ids_must_be_unique_and_spatially_consistent(config):
    config.association = "provided_track_ids"
    rows = [row(0, "a", track_id="same"), row(0, "b", x=400, track_id="same")]
    _, audit = prepare(rows, config)
    assert all(a["reason"] == "missing_or_ambiguous_track_id" for a in audit)
    config.minimum_track_frames = 1
    segments, _ = prepare([row(0, track_id="id"), row(1, x=400, track_id="id")], config)
    assert len(segments) == 2


def test_decision_join_is_by_identity_and_preserves_raw_indices(config):
    rows = [row(2), row(0), row(1), row(1, "duplicate", source_id="tile-2")]
    decisions = [{"frame_index": r["frame_index"], "source_id": r["source_id"], "person_id": r["person_id"],
                  "classification": "duplicate" if r["person_id"] == "duplicate" else "inside",
                  "kept": r["person_id"] != "duplicate"} for r in reversed(rows)]
    segments, audit = prepare(rows, config, decisions, on_pitch=True)
    assert [p["prediction_index"] for p in segments[0]] == [1, 2, 0]
    assert audit[3]["reason"] == "upstream_duplicate"
    with pytest.raises(ValueError, match="one-to-one"):
        prepare(rows, config, decisions[:-1], on_pitch=True)


def test_crop_duplicates_do_not_create_two_lifted_players(config):
    rows = [row(i, p, source_id=f"crop-{i}-{p}") for i in range(3) for p in ("a", "b")]
    segments, audit = prepare(rows, config)
    assert len(segments) == 1 and len(segments[0]) == 3
    assert sum(a["reason"] == "duplicate_2d_pose" for a in audit) == 3


def test_frame_metadata_uses_source_dimensions_and_rejects_conflicts(config, tmp_path):
    config.image_width = config.image_height = None
    clock = tmp_path / "frames.jsonl"
    value = {"frame_index": 0, "timestamp_seconds": 0., "source_width": 1920, "source_height": 1080,
             "width": 128, "height": 128}
    clock.write_text(json.dumps(value))
    config.frames_jsonl = clock
    assert frame_metadata({}, [row(0)], config)[0]["source_width"] == 1920
    clock.write_text(json.dumps(value) + '\n' + json.dumps({**value, "source_width": 128}))
    with pytest.raises(ValueError, match="Conflicting"):
        frame_metadata({}, [row(0)], config)
    clock.write_text(json.dumps({**value, "timestamp_seconds": .1}))
    with pytest.raises(ValueError, match="timestamps"):
        frame_metadata({}, [row(0)], config)


def test_wrong_source_mixture_and_duplicate_records_rejected(config):
    with pytest.raises(ValueError, match="one source"):
        prepare([row(0), row(1, source_video_id="other")], config)
    with pytest.raises(ValueError, match="duplicate"):
        prepare([row(0), row(0)], config)


def test_external_frame_metadata_retains_artifact_source_check(config, tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text(json.dumps({
        "artifact_id": "artifact", "source_sha256": "a" * 64, "pipeline_sha256": "pipeline",
        "format": "ffv1", "frame_count": 1, "created_at_unix": 0, "processing_seconds": 0,
        "pinned": False, "complete": True,
    }))
    config.frames_jsonl = tmp_path / "external-frames.jsonl"
    config.frames_jsonl.write_text(json.dumps({"frame_index": 0, "source_width": 640,
                                            "source_height": 480, "timestamp_seconds": 0.}))
    with pytest.raises(ValueError, match="different sources"):
        frame_metadata({"artifact": str(artifact)}, [row(0, source_video_id="b" * 16)], config)
    assert frame_metadata({"artifact": str(artifact)}, [row(0, source_video_id="a" * 16)], config)


def test_frame_timestamps_must_be_finite_consistent_and_nonnegative(config, tmp_path):
    for invalid in (float("nan"), float("inf"), -.01):
        with pytest.raises(ValueError, match="timestamp"):
            frame_metadata({}, [row(0, timestamp_seconds=invalid)], config)
    with pytest.raises(ValueError, match="timestamps"):
        frame_metadata({}, [row(0), row(0, "b", timestamp_seconds=.1)], config)
    config.frames_jsonl = tmp_path / "frames.jsonl"
    config.frames_jsonl.write_text(json.dumps({"frame_index": 1, "source_width": 640,
                                            "source_height": 480, "timestamp_seconds": .0400001}))
    assert frame_metadata({}, [row(1)], config)  # Accept insignificant float rounding.


def test_export_masks_schema_root_context_and_cache(config, tmp_path):
    rows = [row(i) for i in range(3)]
    rows[1]["keypoints"][9]["confidence"] = 0
    path = archive(tmp_path, rows)
    calls = []
    def factory():
        calls.append(1)
        return FakeBackend()
    def run():
        return lift_archive(prediction_path=path, summary={}, config=config, output_root=tmp_path / "lift", backend_factory=factory)
    first = run()
    assert first["lifted_poses"] == 3 and first["interpolated_input_joints"] == 1
    lifted = pq.read_table(first["outputs"]["poses"]).to_pylist()
    assert lifted[1]["input_coco17"][9]["interpolated"] and not lifted[1]["input_coco17"][9]["observed"]
    assert [j["name"] for j in lifted[0]["joints_h36m17"]] == list(H36M_JOINTS)
    assert all(j["inferred"] for p in lifted for j in p["joints_h36m17"])
    assert lifted[0]["coordinate_space"] == "pelvis_relative_camera"
    assert len(list(csv.DictReader(Path(first["outputs"]["joints_csv"]).open()))) == 51
    assert run()["cache_hit"] and len(calls) == 1
    Path(first["outputs"]["decisions"]).unlink()
    assert not run()["cache_hit"] and len(calls) == 2
    config.keypoint_confidence = .3
    assert run()["outputs"] != first["outputs"]


def test_empty_and_unsupported_archives_preserve_audit_without_model(config, tmp_path):
    def fail():
        pytest.fail("No eligible segments should not load a model")
    path = archive(tmp_path, [])
    empty = lift_archive(prediction_path=path, summary={}, config=config, output_root=tmp_path / "lift", backend_factory=fail)
    assert empty["lifted_poses"] == 0 and empty["coverage"] is None
    assert pq.read_table(empty["outputs"]["poses"]).num_rows == 0
    path = archive(tmp_path, [row(0)])
    skipped = lift_archive(prediction_path=path, summary={}, config=config, output_root=tmp_path / "lift", backend_factory=fail)
    assert skipped["coverage"] == 0 and skipped["decision_counts"] == {"track_too_short": 1}


def test_failed_model_does_not_publish_summary_or_partial_exports(config, tmp_path):
    class Bad:
        def predict(self, *args):
            raise RuntimeError("backend failed")
    path = archive(tmp_path, [row(i) for i in range(3)])
    with pytest.raises(RuntimeError, match="backend failed"):
        lift_archive(prediction_path=path, summary={}, config=config, output_root=tmp_path / "lift", backend_factory=Bad)
    assert not list((tmp_path / "lift").rglob("summary.json"))
    assert not list((tmp_path / "lift").rglob("*.tmp-*"))


def test_saved_cli_reuses_all_model_archives_without_detector_or_video(config, tmp_path, monkeypatch):
    path = archive(tmp_path, [row(i) for i in range(3)])
    summary = {"jobs": [{"job_id": "job", "model_id": "model", "status": "COMPLETE", "outputs": {"parquet": str(path)}}]}
    report = tmp_path / "summary.json"
    report.write_text(json.dumps(summary))
    settings = tmp_path / "settings.yaml"
    settings.write_text(config.model_dump_json())
    monkeypatch.setattr("football_pose.lifting.VideoPoseLifter", lambda c: FakeBackend())
    monkeypatch.setattr(ExperimentRunner, "run", lambda self: pytest.fail("must not rerun 2D detector"))
    result = CliRunner().invoke(app, ["lift-poses", str(report), "--config", str(settings),
                                    "--output-root", str(tmp_path / "lift")])
    assert result.exit_code == 0, result.output
    index = json.loads(next((tmp_path / "lift").glob("lifting-*.json")).read_text())
    assert index["success"] and index["conditions"][0]["jobs"][0]["lifted_poses"] == 3
    summary["jobs"].append({"job_id": "failed", "model_id": "missing", "status": "FAILED"})
    report.write_text(json.dumps({"conditions": [{"method": "baseline", "summary": summary}]}))
    index = lift_report(report, config, tmp_path / "lift")
    assert not json.loads(index.read_text())["success"]


def test_lifting_failure_keeps_completed_detector_status(config, tmp_path):
    summary = {"jobs": [{"job_id": "job", "model_id": "model", "status": "COMPLETE", "outputs": {}}]}
    result = lift_summary(summary, config, tmp_path)
    assert result["status"] == "INCOMPLETE" and result["jobs"][0]["status"] == "FAILED"
    assert summary["jobs"][0]["status"] == "COMPLETE"


def test_settings_paths_hash_and_disabled_default(config, tmp_path):
    assert not ExperimentConfig(name="test", input="unused").pose_lifting.enabled
    with pytest.raises(ValueError, match="checkpoint"):
        PoseLiftingConfig(enabled=True)
    with pytest.raises(ValueError, match="both"):
        PoseLiftingConfig(image_width=640)
    yaml = tmp_path / "config.yaml"
    yaml.write_text(json.dumps({"name": "test", "input": "unused", "pose_lifting": {
        **config.model_dump(mode="json"), "checkpoint": config.checkpoint.name}}))
    assert load_config(yaml, check_paths=False).pose_lifting.checkpoint == config.checkpoint
    assert load_lifting_config(yaml).checkpoint == config.checkpoint
    config.checkpoint.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        config.validate_paths()


def test_normalization_and_gpu_reservation(monkeypatch):
    np.testing.assert_allclose(normalize_coordinates(np.array([[0., 0.], [640., 480.]]), 640, 480),
                               [[-1, -.75], [1, .75]])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        torch_device("cuda:0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert torch_device("cuda:5") == "cuda:1" and torch_device("cpu") == "cpu"


def test_pipeline_stage_and_cache_do_not_relaunch_2d_detector(tmp_path, tiny_video, config, monkeypatch):
    # Use real orchestrator and mock 2D runner; its degenerate pose is correctly skipped.
    experiment = ExperimentConfig.model_validate({
        "name": "lift-e2e", "input": tiny_video, "output_dir": tmp_path / "output",
        "cache": {"root": tmp_path / "artifact"}, "pose_lifting": {
            **config.model_dump(), "image_width": None, "image_height": None},
        "models": [{"id": "mock", "command": ["{python}", str(Path(__file__).parents[1] / "runners/mock/run.py")]}],
    })
    first = ExperimentRunner(experiment).run()
    assert first["success"] and first["pose_lifting"]["status"] == "COMPLETE"
    assert first["pose_lifting"]["jobs"][0]["decision_counts"] == {"insufficient_2d_support_for_tracking": 6}
    experiment.pose_lifting.keypoint_confidence = .3
    second = ExperimentRunner(experiment).run()
    assert second["jobs"][0]["job_id"] == first["jobs"][0]["job_id"]
    assert second["jobs"][0]["attempts"] == 1
    report = {"model_ids": ["mock"], "source_frame_count": 6,
              "conditions": [{"method": "baseline", "status": "COMPLETE", "summary": second}]}
    assert comparison_rows(report)[0]["lifting_status"] == "COMPLETE"


def test_official_checkpoint_chunk_equivalence_and_pelvis_origin():
    torch = pytest.importorskip("torch")
    path = Path(__file__).parents[1] / "models/videopose3d/pretrained_h36m_detectron_coco.bin"
    if not path.is_file():
        pytest.skip("official VideoPose3D checkpoint is not downloaded")
    config = PoseLiftingConfig(enabled=True, checkpoint=path, chunk_frames=3)
    backend = VideoPoseLifter(config)
    xy = np.stack([SKELETON + [100 + i, 50] for i in range(5)])
    times = np.arange(5) / 25
    actual, context = backend.predict(xy, times, 640, 480)
    config.chunk_frames = 128
    reference, _ = backend.predict(xy, times, 640, 480)
    assert actual.shape == (5, 17, 3) and np.isfinite(actual).all()
    assert np.max(np.abs(actual[:, 0])) == 0
    np.testing.assert_allclose(actual, reference, atol=2e-6)
    assert backend.receptive_field == 243 and np.all(context < .05)
