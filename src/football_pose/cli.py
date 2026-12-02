from __future__ import annotations

import json
from pathlib import Path

import typer

from football_pose.artifacts import iter_artifact, load_artifact_manifest
from football_pose.configuration import load_config
from football_pose.experiments import ExperimentRunner
from football_pose.overview import write_overview
from football_pose.preprocessing import REGISTRY


app = typer.Typer(no_args_is_help=True, help="Run modular football pose experiments.")


@app.command("render-pitch-3d")
def render_saved_pitch_3d(
    report: Path,
    output_root: Path = typer.Option(..., help="Destination for offline animated 3D viewers."),
    lifting_report: Path | None = typer.Option(None, help="Separate lifting index for this source report, if needed."),
    model: str | None = typer.Option(None, help="Limit to this model ID."),
    method: str | None = typer.Option(None, help="Limit to this screening condition."),
    start_seconds: float = typer.Option(0., min=0, help="Start timestamp on the original source clock."),
    duration_seconds: float = typer.Option(30., min=.01, max=300, help="Bounded preview window; no model rerun."),
    focal_length_px: float | None = typer.Option(None, min=1, help="Optional original-image focal length; otherwise estimated."),
) -> None:
    from football_pose.pitch_scene import render_pitch_report

    try:
        path = render_pitch_report(report, output_root, lifting_report=lifting_report, model=model, method=method,
                                   start_seconds=start_seconds, duration_seconds=duration_seconds, focal_length_px=focal_length_px)
    except (ValueError, OSError, KeyError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    result = json.loads(path.read_text())
    typer.echo(f"3D pitch index: {path}")
    for entry in result["viewers"]:
        typer.echo(f'{entry["model_id"]}: {entry["viewer"]} ({entry["displayed_poses"]} displayed poses)')
    for entry in result["skipped"]:
        typer.echo(f'Skipped: {entry.get("model_id", "condition")}: {entry["reason"]}', err=True)
    if not result["success"]:
        raise typer.Exit(1)


@app.command("lift-poses")
def lift_saved_poses(
    report: Path,
    config: Path = typer.Option(..., help="Pose-lifting YAML; uses existing 2D archives."),
    output_root: Path = typer.Option(..., help="Destination for player-relative 3D poses and audit tables."),
) -> None:
    from football_pose.lifting import lift_report
    from football_pose.lifting_config import load_lifting_config

    try:
        path = lift_report(report, load_lifting_config(config), output_root)
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Pose lifting: {path}")
    if not json.loads(path.read_text())["success"]:
        raise typer.Exit(1)


@app.command("evaluate-tracking")
def evaluate_tracking(
    report: Path,
    config: Path = typer.Option(..., help="Tracking-evaluation YAML with time/coordinate mapping."),
    output_root: Path = typer.Option(..., help="Destination for presence evaluation; no model inference."),
) -> None:
    from football_pose.tracking_config import load_tracking_config
    from football_pose.tracking_reports import evaluate_report_tracking

    try:
        path = evaluate_report_tracking(report, load_tracking_config(config), output_root)
    except (ValueError, OSError, KeyError, ImportError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Tracking evaluation: {path}")
    typer.echo(f"Comparison: {path.parent / 'comparison.csv'}")
    if not json.loads(path.read_text())["success"]:
        raise typer.Exit(1)


@app.command("render-videos")
def render_saved_videos(
    report: Path,
    output_root: Path = typer.Option(..., help="Mounted destination for new videos; no model inference."),
) -> None:
    from football_pose.visualization import render_report_videos

    try:
        path = render_report_videos(report, output_root)
    except (ValueError, OSError, KeyError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Video index: {path}")


@app.command("export-pitch-locations")
def export_locations(
    report: Path,
    output_root: Path = typer.Option(..., help="Destination on mounted storage; no GPU inference."),
) -> None:
    from football_pose.pitch_locations import export_report_locations

    try:
        path = export_report_locations(report, output_root)
    except (ValueError, OSError, KeyError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Location exports: {path}")


@app.command("compare-pitch")
def compare_pitch_models(
    config: Path,
    reference_checkpoint: Path = typer.Option(..., help="Roboflow sports pitch checkpoint; production weights stay unchanged."),
    output_root: Path = typer.Option(..., help="Mounted storage directory for pitch-only videos and reports."),
    device: int = typer.Option(..., min=0, help="Reserved physical GPU ID, applied to both pitch models."),
) -> None:
    from football_pose.pitch_comparison import compare_pitch

    try:
        summary = compare_pitch(config, reference_checkpoint=reference_checkpoint,
                                output_root=output_root, device=device, progress=typer.echo)
    except (ValueError, OSError, RuntimeError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Summary: {summary}")
    typer.echo(f"Videos and comparison: {summary.parent}")


@app.command("screen-preprocessing")
def screen_preprocessing(
    config: Path,
    device: int = typer.Option(..., min=0, help="Reserved physical GPU ID; applied to every model and pitch/crop detector."),
    methods: list[str] | None = typer.Option(None, "--method", help="Repeat to select conditions; baseline is always included."),
    models: list[str] | None = typer.Option(None, "--model"),
    check_only: bool = typer.Option(False, help="Validate assets, processor settings and Docker images without running experiments."),
) -> None:
    from football_pose.screening import run_screening

    try:
        path = run_screening(
            config, device=device, methods=set(methods or []), models=set(models or []),
            check_only=check_only, progress=typer.echo,
        )
    except (ValueError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if path is not None:
        report = json.loads(path.read_text())
        typer.echo(f"Summary: {path}")
        typer.echo(f"Comparison: {path.parent / 'comparison.md'}")
        if not report["success"]:
            raise typer.Exit(1)


@app.command("evaluate-coco")
def evaluate_coco(
    config: Path,
    limit: int | None = typer.Option(None, min=1, help="Smoke subset, not a benchmark score."),
    models: list[str] | None = typer.Option(None, "--model"),
) -> None:
    from football_pose.coco_evaluation import run_coco

    path = run_coco(config, limit=limit, models=models)
    typer.echo(f"Summary: {path}")
    report = json.loads(path.read_text())
    typer.echo(json.dumps(report, indent=2))
    if not report["success"]:
        raise typer.Exit(1)


@app.command("screen-coco")
def screen_coco(
    config: Path,
    device: int = typer.Option(..., min=0, help="Physical GPU ID reserved in the semaphore."),
    limit: int | None = typer.Option(None, min=1, help="Smoke subset; omit for all COCO images."),
    check_only: bool = typer.Option(False, help="Validate datasets, checkpoints and containers without inference."),
    resume: Path | None = typer.Option(None, help="Resume this suite directory, reusing verified completed jobs."),
) -> None:
    from football_pose.coco_screening import run_coco_screening

    try:
        path = run_coco_screening(config, device=device, limit=limit, check_only=check_only,
                                 resume=resume, progress=typer.echo)
    except (ValueError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if path is not None:
        typer.echo(f"Summary: {path}")
        typer.echo(f"Comparison: {path.parent / 'comparison.csv'}")
        if not json.loads(path.read_text())["success"]:
            raise typer.Exit(1)


@app.command("validate-config")
def validate_config(
    config: Path,
    check_paths: bool = typer.Option(True, help="Require input/checkpoint files to exist."),
) -> None:
    loaded = load_config(config, check_paths=check_paths)
    typer.echo(loaded.model_dump_json(indent=2))


@app.command("list-processors")
def list_processors() -> None:
    for name in sorted((*REGISTRY, "crop")):
        typer.echo(name)


@app.command("build-overview")
def build_overview(
    root: Path,
    output: Path | None = typer.Option(
        None,
        help="Markdown destination; defaults to ROOT/results-overview/records.md.",
    ),
    models: list[str] | None = typer.Option(
        None,
        "--model",
        help="Include only this model ID; repeat to select multiple models.",
    ),
) -> None:
    if not root.is_dir():
        raise typer.BadParameter(f"result root does not exist: {root}")
    try:
        output_path = write_overview(
            root,
            output=output,
            selected_models=set(models or []),
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(output_path)


@app.command("inspect-artifact")
def inspect_artifact(path: Path, count_frames: bool = False) -> None:
    manifest = load_artifact_manifest(path)
    payload = manifest.model_dump(mode="json")
    if count_frames:
        payload["decoded_frame_count"] = sum(1 for _ in iter_artifact(path))
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))


@app.command("run")
def run_experiment(
    config: Path,
    models: list[str] | None = typer.Option(
        None, "--model", help="Run only this model id; repeat to select multiple models."
    ),
    prepare_only: bool = typer.Option(
        False, help="Decode, preprocess, and cache the input without running a model."
    ),
) -> None:
    loaded = load_config(config, check_paths=True)
    requested = set(models or [])
    if requested:
        available = {model.id for model in loaded.models}
        unknown = requested - available
        if unknown:
            raise typer.BadParameter(
                f"unknown model id(s): {', '.join(sorted(unknown))}; "
                f"available: {', '.join(sorted(available))}"
            )
        loaded.models = [model for model in loaded.models if model.id in requested]
    runner = ExperimentRunner(loaded)
    if prepare_only:
        prepared = runner.prepare()
        result = {
            "experiment_id": prepared.experiment_id,
            "pipeline_id": prepared.pipeline_id,
            "artifact": str(prepared.artifact_path),
            "cache_hit": prepared.cache_hit,
            "frame_count": prepared.artifact_manifest.frame_count,
            "format": prepared.artifact_manifest.format,
            "preprocessing_stage_timings": prepared.stage_timings,
            "jersey_diagnostics": runner.prepare_diagnostics(prepared),
            "success": True,
        }
    else:
        result = runner.run()
    typer.echo(json.dumps(result, indent=2, sort_keys=True))
    if not result["success"]:
        raise typer.Exit(code=1)
