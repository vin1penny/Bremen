"""Independent player-presence evaluation settings, never inference parameters."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml


class TrackingEvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    positions: Path | None = None
    match_information: Path | None = None
    game_section: str | None = None
    # UTC instant corresponding to timestamp_seconds == 0 in the prediction clock.
    video_start_utc: datetime | None = None
    time_scale: float = Field(default=1.0, gt=0)
    tracking_origin: Literal["center", "corner"] = "center"
    x_direction: Literal[-1, 1] | None = None
    y_direction: Literal[-1, 1] | None = None
    match_distance_m: float = Field(default=2.0, gt=0)
    boundary_ignore_margin_m: float = Field(default=2.0, ge=0)
    max_interpolation_gap_seconds: float = Field(default=0.12, gt=0)
    # All active players in the tracking feed, including goalkeepers/out-of-view players.
    expected_player_count: int = Field(default=22, ge=1)
    allow_fallback_geometry: bool = False
    # Optional independent official/staff tracks in canonical pitch metres + UTC.
    non_player_positions: Path | None = None
    non_player_distance_m: float = Field(default=2.0, gt=0)
    # Full source-frame clock, including frames with zero detections/crops.
    frames_jsonl: Path | None = None
    cache_root: Path = Path("tracking-cache")

    @field_validator("video_start_utc")
    @classmethod
    def explicit_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("video_start_utc must include an explicit timezone")
        return value

    @model_validator(mode="after")
    def required_alignment(self) -> "TrackingEvaluationConfig":
        if self.enabled:
            for field in ("positions", "match_information", "game_section", "video_start_utc",
                          "x_direction", "y_direction"):
                if getattr(self, field) is None or getattr(self, field) == "":
                    raise ValueError(f"tracking_evaluation.{field} is required when enabled")
        return self

    def resolve_paths(self, base: Path) -> None:
        for field in ("positions", "match_information", "non_player_positions", "frames_jsonl", "cache_root"):
            path = getattr(self, field)
            if path is not None and not path.is_absolute():
                setattr(self, field, (base / path).resolve())

    def validate_paths(self) -> None:
        if self.enabled:
            for field in ("positions", "match_information", "non_player_positions", "frames_jsonl"):
                path = getattr(self, field)
                if path is not None and not path.is_file():
                    raise FileNotFoundError(f"tracking_evaluation.{field} does not exist: {path}")


def load_tracking_config(path: Path) -> TrackingEvaluationConfig:
    path = path.resolve()
    payload = yaml.safe_load(path.read_text()) or {}
    config = TrackingEvaluationConfig.model_validate(payload.get("tracking_evaluation", payload))
    config.resolve_paths(path.parent)
    config.validate_paths()
    return config
