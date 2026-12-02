"""Frozen VideoPose3D inference; no detector, training, calibration or reference input."""
import os

import numpy as np

from football_pose.lifting_config import PoseLiftingConfig


H36M_JOINTS = (
    "pelvis", "right_hip", "right_knee", "right_foot", "left_hip", "left_knee", "left_foot",
    "spine", "thorax", "neck", "head", "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
)
H36M_PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)


def torch_device(requested: str) -> str:
    if not requested.startswith("cuda:"):
        return requested
    physical = requested.split(":")[1]
    reserved = [value.strip() for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if physical not in reserved:
        raise ValueError(f"Pose-lifting physical GPU {physical} must be in CUDA_VISIBLE_DEVICES")
    return f"cuda:{reserved.index(physical)}"


def normalize_coordinates(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    # VideoPose3D's original screen normalization, preserving the aspect ratio.
    return (np.asarray(xy, dtype=np.float32) / width * 2 - [1., height / width]).astype(np.float32)


class VideoPoseLifter:
    def __init__(self, config: PoseLiftingConfig):
        import torch
        from football_pose._vendor.videopose3d.model import TemporalModel

        config.validate_paths()
        self.config = config
        self.device = torch_device(config.device)
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected for pose lifting but is unavailable")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was selected for pose lifting but is unavailable")
        checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
        self.model = TemporalModel(17, 2, 17, [3, 3, 3, 3, 3], channels=1024)
        self.model.load_state_dict(checkpoint["model_pos"], strict=True)
        self.model.requires_grad_(False).eval().to(self.device)
        self.receptive_field = self.model.receptive_field()
        self.torch_version = torch.__version__

    def predict(self, xy: np.ndarray, times: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Resample a contiguous track; chunk with identical temporal context at seams."""
        import torch

        if len(times) < 1 or xy.shape != (len(times), 17, 2) or not np.isfinite(xy).all():
            raise ValueError("Pose lifter needs a finite [frames,17,2] COCO sequence")
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Pose-lifting timestamps must strictly increase")
        duration = times[-1] - times[0]
        grid = np.arange(int(np.ceil(duration * self.config.target_fps)) + 1) / self.config.target_fps
        relative = times - times[0]
        flat = normalize_coordinates(xy, width, height).reshape(len(times), -1)
        resampled = np.stack([np.interp(grid, relative, flat[:, j]) for j in range(34)], axis=-1).reshape(-1, 17, 2)
        pad = (self.receptive_field - 1) // 2
        padded = np.pad(resampled, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        chunks = []
        previous_threads = torch.get_num_threads()
        try:
            if self.device == "cpu":
                torch.set_num_threads(self.config.cpu_threads)
            with torch.inference_mode():
                for offset in range(0, len(grid), self.config.chunk_frames):
                    end = min(offset + self.config.chunk_frames, len(grid))
                    tensor = torch.from_numpy(padded[offset:end + 2 * pad].astype(np.float32))[None].to(self.device)
                    chunks.append(self.model(tensor)[0].cpu().numpy())
        finally:
            if self.device == "cpu":
                torch.set_num_threads(previous_threads)
        prediction = np.concatenate(chunks)
        if prediction.shape != (len(grid), 17, 3) or not np.isfinite(prediction).all():
            raise ValueError("Pose lifter returned invalid coordinates")
        original = np.stack([np.interp(relative, grid, prediction.reshape(len(grid), -1)[:, j])
                             for j in range(51)], axis=-1).reshape(-1, 17, 3)
        original -= original[:, :1]  # Exact pelvis origin; orientation stays camera-relative.
        indices = np.rint(relative * self.config.target_fps).astype(int)
        real_end = int(np.floor(duration * self.config.target_fps + 1e-6))
        support = np.minimum(indices + pad, real_end) - np.maximum(indices - pad, 0) + 1
        return original, np.clip(support / self.receptive_field, 0, 1)
