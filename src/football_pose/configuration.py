from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from football_pose.tracking_config import TrackingEvaluationConfig
from football_pose.lifting_config import PoseLiftingConfig


class ProcessorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentMetadata(BaseModel):
    """Match information saved with each run; only jersey_colors drives pixels."""

    model_config = ConfigDict(extra="allow")

    jersey_colors: dict[str, list[Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]]] = Field(
        default_factory=dict
    )


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    command: list[str] = Field(min_length=1)
    checkpoint: Path | None = None
    auxiliary_checkpoints: dict[str, Path] = Field(default_factory=dict)
    batch_size: int = Field(default=1, ge=1)
    min_batch_size: int = Field(default=1, ge=1)
    devices: list[int] = Field(default_factory=list)
    timeout_seconds: int = Field(default=3600, ge=1)
    environment: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def min_batch_not_larger(self) -> "ModelSpec":
        if self.min_batch_size > self.batch_size:
            raise ValueError("min_batch_size cannot exceed batch_size")
        return self


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Path = Path("artifacts")
    format: Literal["auto", "ffv1", "png_shards"] = "auto"
    shard_size: int = Field(default=256, ge=1)
    pin: bool = True


class VideoOutputConfig(BaseModel):
    """Settings for human-reviewable, annotated experiment videos."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    root: Path = Path("rendered-videos")
    codec: str = Field(default="libx264", min_length=1)
    keypoint_confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    draw_bboxes: bool = True
    draw_regions: bool = True
    draw_radar: bool = True


class JerseyDiagnosticsConfig(BaseModel):
    """Small, separate inspection export; never changes model input or cache keys."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    frame_indices: list[Annotated[int, Field(strict=True, ge=0)]] = Field(
        default_factory=lambda: [0, 1, 2, 3], min_length=1, max_length=16,
    )

    @model_validator(mode="after")
    def unique_frames(self) -> "JerseyDiagnosticsConfig":
        self.frame_indices = sorted(set(self.frame_indices))
        return self


class PitchFilterConfig(BaseModel):
    """Shared pitch-localization and pose-filtering settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    checkpoint: Path | None = None
    checkpoint_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    cache_root: Path = Path("pitch-cache")
    device: str = "0"
    image_size: int = Field(default=640, ge=32)
    batch_size: int = Field(default=1, ge=1)
    detection_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    landmark_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    minimum_landmarks: int = Field(default=4, ge=4, le=32)
    ransac_threshold_cm: float = Field(default=150.0, gt=0.0)
    minimum_inlier_ratio: float = Field(default=0.6, gt=0.0, le=1.0)
    maximum_median_reprojection_cm: float = Field(default=200.0, gt=0.0)
    max_fallback_frames: int = Field(default=0, ge=0)
    pitch_margin_cm: float = Field(default=50.0, ge=0.0)
    pitch_bbox_margin_px: float = Field(default=10.0, ge=0.0)
    ankle_confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    location_keypoint_confidence: float = Field(default=0.2, ge=0.0, le=1.0)
    deduplication_iou: float = Field(default=0.5, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def checkpoint_required_when_enabled(self) -> "PitchFilterConfig":
        if self.enabled and self.checkpoint is None:
            raise ValueError("pitch_filter.checkpoint is required when enabled")
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    input: Path
    output_dir: Path = Path("experiment-output")
    processors: list[ProcessorSpec] = Field(default_factory=list)
    metadata: ExperimentMetadata = Field(default_factory=ExperimentMetadata)
    models: list[ModelSpec] = Field(default_factory=list)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    video_output: VideoOutputConfig = Field(default_factory=VideoOutputConfig)
    jersey_diagnostics: JerseyDiagnosticsConfig = Field(default_factory=JerseyDiagnosticsConfig)
    pitch_filter: PitchFilterConfig = Field(default_factory=PitchFilterConfig)
    tracking_evaluation: TrackingEvaluationConfig = Field(default_factory=TrackingEvaluationConfig)
    pose_lifting: PoseLiftingConfig = Field(default_factory=PoseLiftingConfig)
    fail_fast: bool = False

    @model_validator(mode="after")
    def validate_unique_components(self) -> "ExperimentConfig":
        crop_count = sum(spec.type == "crop" for spec in self.processors)
        if crop_count > 1:
            raise ValueError("a pipeline may contain at most one crop boundary")
        model_ids = [model.id for model in self.models]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("model ids must be unique")
        if self.tracking_evaluation.enabled and not self.pitch_filter.enabled:
            raise ValueError("tracking_evaluation requires pitch_filter.enabled")
        return self

    def resolved_processors(self) -> list[ProcessorSpec]:
        """Resolve per-match colors without mutating reusable processor specs."""
        processors = [spec.model_copy(deep=True) for spec in self.processors]
        if (
            self.jersey_diagnostics.enabled
            and any(spec.type == "jersey_color_enhance" for spec in processors)
            and len(processors) != 1
        ):
            raise ValueError(
                "jersey_diagnostics currently requires a standalone jersey_color_enhance "
                "processor; disable diagnostics for combined preprocessing chains"
            )
        for spec in processors:
            if spec.type == "jersey_color_enhance" and "colors" not in spec.params:
                colors = sorted({
                    color.upper()
                    for samples in self.metadata.jersey_colors.values()
                    for color in samples
                })
                if not colors:
                    raise ValueError(
                        "jersey_color_enhance requires at least one color in "
                        "metadata.jersey_colors or explicit processor params.colors"
                    )
                spec.params["colors"] = colors
        return processors


def _resolve_path(base: Path, value: Path | None) -> Path | None:
    if value is None or value.is_absolute():
        return value
    return (base / value).resolve()


def _resolve_checkpoint_parameters(value: Any, base: Path) -> Any:
    if isinstance(value, dict):
        resolved: dict[str, Any] = {}
        for key, item in value.items():
            if key == "checkpoint" and isinstance(item, (str, Path)):
                resolved[key] = str(_resolve_path(base, Path(item)))
            else:
                resolved[key] = _resolve_checkpoint_parameters(item, base)
        return resolved
    if isinstance(value, list):
        return [_resolve_checkpoint_parameters(item, base) for item in value]
    return value


def _parameter_checkpoints(value: Any) -> list[Path]:
    paths: list[Path] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "checkpoint" and isinstance(item, (str, Path)):
                paths.append(Path(item))
            else:
                paths.extend(_parameter_checkpoints(item))
    elif isinstance(value, list):
        for item in value:
            paths.extend(_parameter_checkpoints(item))
    return paths


def load_config(path: str | Path, *, check_paths: bool = True) -> ExperimentConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    config = ExperimentConfig.model_validate(raw)
    base = config_path.parent
    config.input = _resolve_path(base, config.input)  # type: ignore[assignment]
    config.output_dir = _resolve_path(base, config.output_dir)  # type: ignore[assignment]
    config.cache.root = _resolve_path(base, config.cache.root)  # type: ignore[assignment]
    config.video_output.root = _resolve_path(base, config.video_output.root)  # type: ignore[assignment]
    config.pitch_filter.checkpoint = _resolve_path(base, config.pitch_filter.checkpoint)
    config.pitch_filter.cache_root = _resolve_path(base, config.pitch_filter.cache_root)  # type: ignore[assignment]
    config.tracking_evaluation.resolve_paths(base)
    config.pose_lifting.resolve_paths(base)
    for processor in config.processors:
        processor.params = _resolve_checkpoint_parameters(processor.params, base)
    for model in config.models:
        model.checkpoint = _resolve_path(base, model.checkpoint)
        model.auxiliary_checkpoints = {
            name: _resolve_path(base, checkpoint)
            for name, checkpoint in model.auxiliary_checkpoints.items()
        }
    if check_paths:
        validate_config_paths(config)
    return config


def validate_config_paths(config: ExperimentConfig) -> None:
    """Validate an expanded config as well as one loaded from YAML."""
    processors = config.resolved_processors()
    config.tracking_evaluation.validate_paths()
    config.pose_lifting.validate_paths()
    if not config.input.is_file():
        raise FileNotFoundError(f"input video does not exist: {config.input}")
    for model in config.models:
        if model.checkpoint is not None and not model.checkpoint.is_file():
            raise FileNotFoundError(
                f"checkpoint for model {model.id!r} does not exist: {model.checkpoint}"
            )
        for name, checkpoint in model.auxiliary_checkpoints.items():
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"{name} checkpoint for model {model.id!r} does not exist: {checkpoint}"
                )
    if config.pitch_filter.enabled:
        validate_pitch_checkpoint(config.pitch_filter)
    for processor in processors:
        for checkpoint in _parameter_checkpoints(processor.params):
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"checkpoint for processor {processor.type!r} does not exist: {checkpoint}"
                )


def validate_pitch_checkpoint(config: PitchFilterConfig) -> str:
    """Check the selected file identity before accepting cached or fresh geometry."""
    from football_pose.artifacts import sha256_file

    if config.checkpoint is None:
        raise ValueError("pitch-filter checkpoint is required")
    if not config.checkpoint.is_file():
        raise FileNotFoundError(f"pitch-filter checkpoint does not exist: {config.checkpoint}")
    actual = sha256_file(config.checkpoint)
    if config.checkpoint_sha256 is not None and actual != config.checkpoint_sha256:
        raise ValueError(f"pitch-filter checkpoint SHA-256 mismatch: {config.checkpoint}; use the selected, verified weights")
    return actual
