# Player-relative 3D pose lifting

The optional `pose_lifting` stage applies a frozen **VideoPose3D** temporal model
to the saved COCO-17 predictions from YOLO26, OpenPose or HRNet. It estimates
17 Human3.6M joints in 3D, with the pelvis exactly at `(0, 0, 0)`. No retraining,
video decoding, reference tracking or reference 3D poses are used by this stage.

The model follows [Pavllo et al., CVPR 2019](https://arxiv.org/abs/1811.11742).
We use the authors' [COCO-input checkpoint and inference architecture](https://github.com/facebookresearch/VideoPose3D/blob/main/INFERENCE.md),
trained on Human3.6M. The unmodified temporal-model implementation and its
CC BY-NC 4.0 license are retained under `src/football_pose/_vendor/videopose3d/`.
That directory records the upstream commit, checkpoint URL and SHA-256.

## Implementation status — 2026-11-19

Implemented locally for all three canonical 2D model outputs. The official
checkpoint passed a real CPU inference/chunk-consistency smoke test, and the
lifting-stage regression run passed 126 tests with two unrelated FSRCNN checkpoint
skips. These checks do not measure football 3D accuracy. No completed real football
lifting run has yet been verified locally. The author confirmed that the future
reference is player-relative; its remaining coordinate/joint conventions are pending.

## Setup and execution

From the repository root, install the optional dependencies in the orchestrator's
environment. This does not alter the three isolated 2D model environments:

```shell
.venv/bin/python -m pip install -r requirements/lifting.txt
mkdir -p models/videopose3d
curl -fL https://dl.fbaipublicfiles.com/video-pose-3d/pretrained_h36m_detectron_coco.bin \
  -o models/videopose3d/pretrained_h36m_detectron_coco.bin
```

The checkpoint is approximately 68 MB and stays in the ignored `models/`
directory. Configuration validation checks its pinned SHA-256 before use.
The implementation loads weights with `torch.load(weights_only=True)`.

To process an existing experiment `summary.json` or football `screening.json`:

```shell
PYTHONPATH=src .venv/bin/python -m football_pose lift-poses /path/to/summary.json \
  --config configs/pose-lifting.example.yaml \
  --output-root experiment-output/pose-lifting
```

This command reads the saved raw Parquet predictions and frame metadata and
applies lifting to every completed model job in the report. It never launches
a 2D detector. Failed source jobs remain explicitly skipped and make the aggregate
result incomplete; their output is not substituted with a score of zero.

For future runs, copy the `pose_lifting` block from
[the example configuration](../configs/pose-lifting.example.yaml) into the normal
experiment YAML. Paths resolve relative to that YAML. Lifting then runs after
inference and pitch filtering, before the independent tracking-presence evaluation.
The screening comparison CSV includes status, lifted-pose count, coverage, time
and a link to the lifting summary. Existing detection counts are unchanged.

CPU is the default and has been tested locally. `mps` and `cuda:N` are available
but have not been hardware-tested here. CUDA `N` means a **physical reserved GPU**,
which must appear in `CUDA_VISIBLE_DEVICES`; it is mapped to the logical device
inside that reservation. There is no silent fallback when a device is unavailable.

## Inputs and temporal support

1. Read original-frame pixel coordinates, timestamps and image dimensions.
   Normally dimensions come from the saved artifact's `frames.jsonl`.
   If that artifact is unavailable, provide `frames_jsonl`, or both
   `image_width` and `image_height`. These must be the original image dimensions,
   not the dimensions of a crop, tile or enlarged image. Existing artifact source
   identity and timestamp checks still apply when external metadata is supplied.
2. Select inputs. `auto` uses only kept on-pitch predictions when the source report
   enabled pitch filtering; otherwise it uses all predictions. `all` and `on_pitch`
   override this. Upstream duplicates are always excluded. Without an upstream
   duplicate decision, near-identical poses from different crop/tile packets are
   suppressed using median shared-joint distance divided by pose size (default 0.04).
   Same-packet people are not merged by this additional check.
3. Associate people between consecutive source frames using a one-to-one assignment
   of 2D joint distances. At least six confident, in-image joints are required.
   Distance is normalized by the smaller pose's visible-joint extent; the default
   maximum ratio is 0.3 and a best/second-best difference of 0.05 or less is ambiguous.
   Size changes outside a factor of two are rejected. Ambiguous associations,
   missing frames, time gaps above 0.12 s, changed image dimensions and explicit
   `break_before_frames` cuts start new segments. `person_id` is a per-frame label,
   not a player identity. `provided_track_ids` is an opt-in alternative, still
   checked for uniqueness and spatial consistency.
4. Require all 17 COCO input joints to be supported. A joint is observed only when
   its score is positive, at least 0.2 and its coordinates lie inside the image.
   Linear interpolation may fill an internal joint gap only when its two observed
   endpoints are at most 0.12 s apart. It does not extrapolate missing end joints
   or bridge identity breaks. Unresolved frames are skipped and split segments;
   each remaining segment needs at least three frames. Original scores and the
   separate observed/interpolated masks are retained.
5. Normalize coordinates using `2 * pixels / image_width - [1, height / width]`.
   Resample the continuous supported sequence to 50 Hz for the pretrained model,
   then interpolate its 3D output back to the original timestamps. This is a
   configurable inference convention, not extra measured motion. The temporal
   receptive field is 243 samples (about 4.86 s at 50 Hz). At sequence boundaries,
   repeat the boundary poses. Chunking bounds the neural-network input size while
   preserving the same temporal context at chunk seams.

Three frames are only a minimum for emitting an estimate, not evidence that its
temporal support is sufficient. `temporal_context_fraction` records how much of
the receptive field lies within the available track's time span; it includes
resampling and any allowed interpolation. It is **not a confidence score or a
fraction of independently observed joints**. A short clip can have very little
real temporal context. Deliberately subsampled archives with nonconsecutive
source frame indices are split by the current conservative policy.

## Exports and coordinate meaning

Each source archive gets a content-addressed result directory containing:

- `poses-3d.parquet`: one row per successfully lifted source prediction, including
  its original archive row index and identifiers, input COCO coordinates/scores,
  support masks, named Human3.6M 3D joints and local segment identity.
- `joints-3d.csv`: one row per output joint with `(x_m, y_m, z_m)` and source
  prediction/frame/segment identifiers.
- `lifting-decisions.csv`: one row for **every** raw 2D prediction, with lifted,
  skipped or excluded status and its reason.
- `summary.json`: counts, timings, joint names/parents, settings, package versions,
  source/metadata/checkpoint/code hashes and output paths. This is the completion
  marker. `COMPLETE` means processing finished; it can still report zero lifted poses.

Coordinates are **pelvis-relative in camera axes**: x right, y down, z forward.
Their units are nominal metres learned from Human3.6M; individual body scale has
not been independently calibrated. These are neither absolute pitch coordinates
nor axes rotated to face the player's body. A pitch-plane homography is not used
to assign heights or depths to joints above the ground.

The output skeleton is Human3.6M-17, not COCO-17. The pelvis, spine, thorax, neck
and head therefore must not be compared by index against COCO landmarks. Every
3D output joint is explicitly marked `inferred`; the stage supplies no calibrated
per-joint 3D confidence. Its 17 inferred joints never increase the measured 2D
keypoint count or change correct-player, missed-player or hallucination counts.

Coverage is `lifted_poses / source_predictions`, including excluded predictions
in the raw denominator. Always inspect the accompanying reason counts. Requiring
all COCO joints, including eyes and ears, can disproportionately exclude distant,
occluded or rear-facing players; evaluation of only the lifted subset would be
selective. Geometric associations remain estimates and can switch identities at
crossings or undetected camera cuts. The indoor Human3.6M training domain does
not establish accuracy on wide-angle football footage.

The future player-relative 3D reference still needs its joint definitions,
root, orientation, units and time/player alignment established. Direct or
rotation-aligned pose errors can then be added under a declared protocol.
No 3D reference comparison or accuracy claim is implemented by this lifting stage.

For qualitative inspection, the [animated 3D pitch viewer](3d-pitch-viewer.md)
combines these poses with saved pitch locations and an estimated camera orientation.
It offers a 3D-only replay and synchronized original-video comparison; its explicit
grounding/calibration assumptions do not modify lifting or evaluation results.

## Recovery and timing

Lifting has its own cache. Changing lifting settings, weights, source predictions,
frame metadata, pitch decisions, lifting code or recorded runtime versions changes
its identity. All expected export files must exist before a cache result is reused.
Outputs use temporary files and publish the summary last. A lifting failure leaves
completed 2D jobs intact and marks the optional stage incomplete.

The result records inference-processing time (`model_seconds`, including temporal
resampling and coordinate conversion) and total wall time. A reused result is
marked `cache_hit`; its new wall time is cache lookup time, while model time is
retained from the original computation. The backend is reused across model jobs
within one condition; the first uncached job also pays its initialization cost.
Changing lifting-only settings does not change 2D job identities. For older
archives, use `lift-poses` to avoid any inference-cache changes caused by upgrading
the surrounding orchestration code.
