"""Settings for a separate, frozen COCO-to-H36M pose lifting stage."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


OFFICIAL_CHECKPOINT_SHA256 = "d3219e005b50591f694da5cbaf6849f060d6b2cf895864a779f8a992ac63a232"


class PoseLiftingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    enabled: bool = False
    checkpoint: Path | None = None
    checkpoint_sha256: str = Field(default=OFFICIAL_CHECKPOINT_SHA256, pattern=r"^[a-f0-9]{64}$")
    device: str = Field(default="cpu", pattern=r"^(cpu|mps|cuda:[0-9]+)$")
    input_selection: Literal["auto", "all", "on_pitch"] = "auto"
    # Never interpret per-frame person_id as a persistent identity.
    association: Literal["geometry", "provided_track_ids"] = "geometry"
    break_before_frames: list[int] = Field(default_factory=list)
    keypoint_confidence: float = Field(default=.2, ge=0, le=1)
    minimum_tracking_joints: int = Field(default=6, ge=3, le=17)
    minimum_track_frames: int = Field(default=3, ge=1)
    maximum_frame_gap_seconds: float = Field(default=.12, gt=0)
    maximum_joint_gap_seconds: float = Field(default=.12, ge=0)
    association_distance_ratio: float = Field(default=.3, gt=0, le=1)
    ambiguity_margin: float = Field(default=.05, ge=0, lt=1)
    duplicate_distance_ratio: float = Field(default=.04, ge=0, lt=1)
    target_fps: float = Field(default=50., gt=0, le=240)
    chunk_frames: int = Field(default=128, ge=1, le=1024)
    cpu_threads: int = Field(default=4, ge=1, le=32)
    frames_jsonl: Path | None = None
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def coherent_settings(self):
        if self.enabled and self.checkpoint is None:
            raise ValueError("pose_lifting.checkpoint is required when enabled")
        if (self.image_width is None) != (self.image_height is None):
            raise ValueError("Set both image_width and image_height, in original-frame pixels")
        if any(index < 0 for index in self.break_before_frames):
            raise ValueError("break_before_frames must contain nonnegative source frame indices")
        return self

    def resolve_paths(self, base: Path) -> None:
        for key in ("checkpoint", "frames_jsonl"):
            path = getattr(self, key)
            if path is not None and not path.is_absolute():
                setattr(self, key, (base / path).resolve())

    def validate_paths(self) -> None:
        if not self.enabled:
            return
        from football_pose.artifacts import sha256_file
        if not self.checkpoint or not self.checkpoint.is_file():
            raise FileNotFoundError(f"Pose-lifting checkpoint does not exist: {self.checkpoint}")
        if sha256_file(self.checkpoint) != self.checkpoint_sha256:
            raise ValueError("Pose-lifting checkpoint SHA-256 mismatch")
        if self.frames_jsonl is not None and not self.frames_jsonl.is_file():
            raise FileNotFoundError(f"Frame metadata does not exist: {self.frames_jsonl}")


def load_lifting_config(path: Path) -> PoseLiftingConfig:
    path = path.resolve()
    payload = yaml.safe_load(path.read_text()) or {}
    config = PoseLiftingConfig.model_validate(payload.get("pose_lifting", payload))
    config.resolve_paths(path.parent)
    config.validate_paths()
    return config
