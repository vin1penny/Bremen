import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from football_pose.archive import PREDICTION_SCHEMA
from football_pose.artifacts import sha256_file, stable_hash
from football_pose.cli import app
from football_pose.lifting import POSE_SCHEMA
from football_pose.lifting_backend import H36M_JOINTS
from football_pose.lifting_config import PoseLiftingConfig
from football_pose.lifting_tracks import frame_metadata
from football_pose.pitch_filter import PitchGeometryFrame, PitchGeometryManifest
from football_pose.pitch_scene import build_scene, render_pitch_report, write_viewer
from football_pose.pitch_scene_geometry import camera_from_homography, place_skeleton


def camera_fixture(width=1920, height=1080, focal=1400):
    centre = np.array([52.5, -32., 26.])
    forward = np.array([52.5, 34., 0.]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.]); right /= np.linalg.norm(right)
    r = np.array([right, np.cross(forward, right), forward])
    t = -r @ centre
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    h = np.diag([100, 100, 1.]) @ np.linalg.inv(k @ np.column_stack([r[:, :2], t]))
    return h, r, centre


def body():
    return np.array([[0, 0, 0], [.13, 0, 0], [.13, 0, -.45], [.13, .05, -.9],
                     [-.13, 0, 0], [-.13, 0, -.45], [-.13, .05, -.9], [0, 0, .25],
                     [0, 0, .5], [0, 0, .6], [0, 0, .8], [-.23, 0, .5], [-.35, 0, .22],
                     [-.4, 0, -.05], [.23, 0, .5], [.35, 0, .22], [.4, 0, -.05]])


def test_camera_recovers_rotation_focal_and_correct_scale_and_sign():
    h, r, centre = camera_fixture()
    for scale in (1., -3., .001):
        result = camera_from_homography(h * scale, 1920, 1080)
        assert result["focal_length_px"] == pytest.approx(1400)
        np.testing.assert_allclose(result["camera_to_pitch"], r.T, atol=1e-10)
        np.testing.assert_allclose(result["camera_position_m"], centre, atol=1e-9)
    assert camera_from_homography(h, 1920, 1080, 1400)["mode"] == "supplied_focal_length"
    with pytest.raises(ValueError):
        camera_from_homography(h, 1920, 1080, 300)


def test_camera_rejects_unobservable_nonfinite_and_singular_fits():
    for h in (np.eye(3), np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError):
            camera_from_homography(h, 1920, 1080)


def test_grounding_preserves_relative_bones_and_supports_single_ankle():
    _, r, _ = camera_fixture()
    world = body()
    cam = world @ r.T
    placed = place_skeleton(cam, r.T, [20, 30])
    np.testing.assert_allclose(placed - placed[:1], world, atol=1e-12)
    np.testing.assert_allclose(placed[[3, 6], :2].mean(axis=0), [20, 30])
    assert min(placed[[3, 6], 2]) == pytest.approx(0)
    single = place_skeleton(cam, r.T, [20, 30], (6,))
    np.testing.assert_allclose(single[6], [20, 30, 0], atol=1e-12)
    with pytest.raises(ValueError, match="rotation"):
        place_skeleton(cam, -r.T, [20, 30])


@pytest.fixture
def inputs(tmp_path):
    h, r, _ = camera_fixture()
    raw, poses, locations = [], [], []
    cam = body() @ r.T
    for i in range(4):
        item = {"experiment_id": "exp", "pipeline_id": "pipe", "model_id": "model", "source_video_id": "a" * 16,
                "source_id": f"frame-{i}", "person_id": "person", "frame_index": i, "timestamp_seconds": i / 25,
                "coordinate_space": "original_frame", "keypoints": [{"x": 500. + j, "y": 500., "confidence": .9, "visibility": None} for j in range(17)],
                "inference_time_ms": 1., "track_id": None, "crop_id": None, "source_bbox": [400, 400, 520, 520]}
        raw.append(item)
        poses.append({**{k: item[k] for k in ("experiment_id", "pipeline_id", "model_id", "source_video_id", "source_id", "person_id", "frame_index", "timestamp_seconds")},
                      "prediction_index": i, "segment_id": "segment-1", "coordinate_space": "pelvis_relative_camera", "units": "metres",
                      "input_coco17": [{"x": 500., "y": 500., "confidence": .9, "input_x": 500., "input_y": 500.,
                                        "observed": True, "interpolated": False} for _ in range(17)],
                      "joints_h36m17": [{"name": name, "x_m": float(cam[j, 0]), "y_m": float(cam[j, 1]), "z_m": float(cam[j, 2]), "inferred": True}
                                         for j, name in enumerate(H36M_JOINTS)], "temporal_context_fraction": .04, "interpolated_coco_joints": 0})
        locations.append({**item, "prediction_index": i, "kept": True, "projection_status": "projected", "pitch_x_m": 20. + i,
                          "pitch_y_m": 30., "anchor_method": "ankles", "image_x_px": 515.5, "image_y_px": 500.})
    archive = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist(raw, schema=PREDICTION_SCHEMA), archive)
    pose_path = tmp_path / "poses.parquet"
    pq.write_table(pa.Table.from_pylist(poses[:3], schema=POSE_SCHEMA), pose_path)  # Last raw detection has no lifted pose.
    config = PoseLiftingConfig(enabled=True, checkpoint="unused", image_width=1920, image_height=1080)
    lifting = {"job_id": "job", "model_id": "model", "status": "COMPLETE", "outputs": {"poses": str(pose_path)},
               "provenance": {"prediction_sha256": sha256_file(archive), "settings": config.model_dump(mode="json"),
                              "frame_metadata_sha256": stable_hash(frame_metadata({}, raw, config))}}
    geometry = PitchGeometryManifest(geometry_id="geo", source_sha256="a" * 64, checkpoint_sha256="b" * 64, settings={},
        frame_count=4, observed_frames=3, bbox_frames=0, usable_frames=3, processing_seconds=0,
        frames=[PitchGeometryFrame(frame_index=i, homography=h.ravel().tolist() if i != 1 else None,
                                   source="observed" if i != 1 else "unavailable", landmarks=10, inliers=10) for i in range(4)])
    job = {"job_id": "job", "model_id": "model", "status": "COMPLETE", "outputs": {"parquet": str(archive)}}
    return dict(summary={"configuration": {"input": str(tmp_path / "absent-video.mov")}}, job=job, lifting=lifting,
                locations=locations, geometry=geometry)


def test_scene_joins_by_index_preserves_missing_frames_and_camera_failures(inputs):
    inputs["locations"].reverse()
    scene = build_scene(**inputs)
    assert len(scene["frames"]) == 4
    assert [len(f["players"]) for f in scene["frames"]] == [1, 0, 1, 0]
    assert scene["frames"][1]["camera_error"] == "pitch_geometry_unavailable"
    assert scene["frames"][3]["excluded"]["not_lifted"] == 1
    assert scene["frames"][0]["until"] == pytest.approx(.04)
    np.testing.assert_allclose(np.array(scene["frames"][0]["players"][0]["joints"])[[3, 6], :2].mean(axis=0), [20, 30])
    assert len(build_scene(**inputs, start_seconds=.05, duration_seconds=.05)["frames"]) == 1


def test_scene_does_not_hold_pose_across_missing_source_frame(inputs):
    # Missing source indices retain their original timing; no invented sample fills the gap.
    inputs["lifting"]["provenance"]["settings"]["frames_jsonl"] = None
    data = pq.read_table(inputs["job"]["outputs"]["parquet"]).to_pylist()
    for i, row in enumerate(data):
        row["frame_index"] += 10 if i else 0
        row["timestamp_seconds"] = row["frame_index"] / 25
    path = Path(inputs["job"]["outputs"]["parquet"])
    pq.write_table(pa.Table.from_pylist(data, schema=PREDICTION_SCHEMA), path)
    inputs["lifting"]["provenance"]["prediction_sha256"] = sha256_file(path)
    inputs["lifting"]["provenance"]["frame_metadata_sha256"] = stable_hash(frame_metadata({}, data,
        PoseLiftingConfig.model_validate(inputs["lifting"]["provenance"]["settings"])))
    # Use no lifted poses to isolate sparse-clock behavior.
    pq.write_table(pa.Table.from_pylist([], schema=POSE_SCHEMA), inputs["lifting"]["outputs"]["poses"])
    for location, row in zip(inputs["locations"], data):
        location.update(frame_index=row["frame_index"], timestamp_seconds=row["timestamp_seconds"])
    scene = build_scene(**inputs)
    assert scene["frames"][0]["until"] == pytest.approx(.04)
    assert scene["frames"][1]["time"] == pytest.approx(.44)
    assert scene["timeline"]["end"] == 30 and not scene["timeline"]["complete_source_clock"]


def test_scene_rejects_changed_lifting_dimensions(inputs):
    inputs["lifting"]["provenance"]["settings"]["image_width"] = 1280
    with pytest.raises(ValueError, match="metadata changed"):
        build_scene(**inputs)


def test_original_video_recovers_empty_crop_tail(inputs, tiny_video):
    digest = sha256_file(tiny_video)
    inputs["summary"]["configuration"]["input"] = str(tiny_video)
    inputs["geometry"].source_sha256 = digest
    raw_path = Path(inputs["job"]["outputs"]["parquet"])
    pose_path = Path(inputs["lifting"]["outputs"]["poses"])
    raw = pq.read_table(raw_path).to_pylist()
    poses = pq.read_table(pose_path).to_pylist()
    for rows in (raw, poses, inputs["locations"]):
        for row in rows:
            row.update(source_video_id=digest[:16], timestamp_seconds=row["frame_index"] / 10)
    pq.write_table(pa.Table.from_pylist(raw, schema=PREDICTION_SCHEMA), raw_path)
    pq.write_table(pa.Table.from_pylist(poses, schema=POSE_SCHEMA), pose_path)
    settings = inputs["lifting"]["provenance"]["settings"]
    settings.update(image_width=64, image_height=48)
    inputs["lifting"]["provenance"].update(prediction_sha256=sha256_file(raw_path),
        frame_metadata_sha256=stable_hash(frame_metadata({}, raw, PoseLiftingConfig.model_validate(settings))))
    scene = build_scene(**inputs, duration_seconds=1.)
    assert len(scene["frames"]) == 6
    assert all(f["raw_predictions"] == 0 and not f["players"] for f in scene["frames"][-2:])
    assert scene["timeline"]["complete_source_clock"] and scene["timeline"]["end"] == pytest.approx(.6)


@pytest.mark.parametrize("mutation", ["hash", "source", "location", "duplicate_location", "units", "joint_order"])
def test_scene_rejects_mismatched_inputs(inputs, mutation):
    if mutation == "hash":
        inputs["lifting"]["provenance"]["prediction_sha256"] = "wrong"
    elif mutation == "source":
        inputs["geometry"].source_sha256 = "c" * 64
    elif mutation == "location":
        inputs["locations"][0]["person_id"] = "other"
    elif mutation == "duplicate_location":
        inputs["locations"].append(inputs["locations"][0])
    else:
        path = inputs["lifting"]["outputs"]["poses"]
        poses = pq.read_table(path).to_pylist()
        if mutation == "units":
            poses[0]["units"] = "mm"
        else:
            poses[0]["joints_h36m17"].reverse()
        pq.write_table(pa.Table.from_pylist(poses, schema=POSE_SCHEMA), path)
    with pytest.raises(ValueError):
        build_scene(**inputs)


def test_single_ankle_and_non_ankle_grounding_are_explicit(inputs):
    inputs["locations"][0].update(anchor_method="ankle", image_x_px=515.)
    inputs["locations"][2]["anchor_method"] = "bbox_bottom_center"
    scene = build_scene(**inputs)
    first = scene["frames"][0]["players"][0]
    np.testing.assert_allclose(first["joints"][6], [20, 30, 0], atol=1e-5)
    assert first["placement"] == "single_foot_at_ground_anchor"
    assert scene["frames"][2]["players"][0]["placement"].startswith("approximate_")


def test_html_escapes_untrusted_names_and_has_no_external_dependencies(inputs, tmp_path):
    scene = build_scene(**inputs)
    scene["title"] = '</script><script>alert("bad")</script>'
    path = tmp_path / "viewer.html"
    write_viewer(scene, path)
    html = path.read_text()
    assert scene["title"] not in html
    assert '\\u003c/script>' in html
    assert '<script src=' not in html and 'fetch(' not in html


def test_cli_reports_missing_lifting_without_rerunning_inference(inputs, tmp_path, monkeypatch):
    from football_pose.experiments import ExperimentRunner
    monkeypatch.setattr(ExperimentRunner, "run", lambda self: pytest.fail("No inference for visualization"))
    report = tmp_path / "summary.json"
    report.write_text(json.dumps({**inputs["summary"], "jobs": [inputs["job"]]}))
    result = CliRunner().invoke(app, ["render-pitch-3d", str(report), "--output-root", str(tmp_path / "view")])
    assert result.exit_code == 1
    assert "needs_completed_2d_and_lifting_jobs" in result.output


def test_report_accepts_standalone_lifting_index(inputs, tmp_path, monkeypatch):
    # Locations export is already separately tested; use this fixture at the boundary.
    from types import SimpleNamespace
    location_path = tmp_path / "locations.parquet"
    pq.write_table(pa.Table.from_pylist(inputs["locations"]), location_path)
    monkeypatch.setattr("football_pose.pitch_scene.export_pitch_locations", lambda **kw: SimpleNamespace(player_parquet=location_path))
    geometry_path = tmp_path / "geometry.json"
    geometry_path.write_text(inputs["geometry"].model_dump_json())
    summary = inputs["summary"]
    summary["configuration"]["pitch_filter"] = {}
    summary["pitch_filter"] = {"geometry": str(geometry_path)}
    inputs["job"]["outputs"]["pitch_decisions"] = "fixture"
    summary["jobs"] = [inputs["job"]]
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    index = tmp_path / "lifting.json"
    index.write_text(json.dumps({"source_report": str(path), "conditions": [{"method": None, "jobs": [inputs["lifting"]]}]}))
    result = json.loads(render_pitch_report(index, tmp_path / "view").read_text())
    assert result["success"] and result["viewers"][0]["displayed_poses"] == 2
    assert Path(result["viewers"][0]["viewer"]).is_file()
