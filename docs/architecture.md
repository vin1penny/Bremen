# Thesis experiment architecture

## Data flow

```mermaid
flowchart LR
    V["MP4 / MOV / MKV"] --> D["PyAV decode + presentation timestamps"]
    V --> F["Cached pitch localization"]
    D --> P["Ordered preprocessing pipeline"]
    P --> T["Optional deterministic tiles"]
    P --> C["Optional YOLO detection + tracked crops"]
    T --> C
    T --> A
    C --> A["Content-addressed lossless artifact"]
    P --> A
    A --> Y["YOLO Pose: all selected GPUs"]
    Y --> O["OpenPose: all selected GPUs"]
    O --> H["HRNet-W32 + YOLO player detector: all selected GPUs"]
    Y --> R["Validated COCO-17 JSONL"]
    H --> R
    O --> R
    R --> Q["Zstd Parquet + provenance"]
    F --> S["Pitch-region geometry"]
    Q --> X["Cross-region duplicate removal"]
    X --> S
    S --> K["On-pitch Parquet + decision audit"]
    K --> E["Tracking-based player-presence evaluation"]
    Q --> L["Optional temporal COCO-17 to Human3.6M-17 lifting"]
    K --> L
    L --> J["Pelvis-relative 3D archive + support/decision audit"]
    J --> W["Offline 3D pitch replay + optional source video comparison"]
    F --> W
```

The model arrows describe scheduling, not data dependence: every model reads the same immutable artifact. Models run serially to give each one all selected GPUs and to avoid cross-model memory contention. Within a model, artifact sequence index modulo GPU count assigns frames or crops to independent processes. Their records are schema-validated, checked for duplicate identities, sorted deterministically, and atomically merged.

HRNet is top-down: its runner uses the existing trained YOLO football player
detector to turn full-frame or tiled packets into person crops before pose
inference. Already detected person-crop packets bypass detection. Crop transforms
are composed with the packet's source transform, so HRNet also outputs original
video coordinates. The adapter never advances a tracker separately for each tile;
the optional shared crop processor handles frame-level tracking. HRNet model wall
time includes its detector and crop stage; comparisons use its own fixed-protocol
baseline. Generic MMDetection human detection is disabled.

Pitch localization is independent of preprocessing and pose inference. One
production model is used everywhere: the selected Roboflow sports YOLOv8x
32-landmark checkpoint, at 640/batch 1, with our 105x68 m Weserstadion template.
Active YAML pins its path and `checkpoint_sha256`; config validation and geometry
preparation reject any mismatching file before inference/cache reuse. Historical
comparison configs remain explicitly separate. Changing pitch weights changes
geometry/decision/video identity, not person-pose weights or preprocessing.
One source/checkpoint/settings combination creates a reusable geometry manifest. Each pose
job preserves its raw archive, removes only cross-region IoU duplicates, classifies a
person's ankle or box-bottom ground point, and writes a separate on-pitch archive plus
one auditable decision per raw prediction. Missing or rejected geometry never mutates
the raw archive.

## Stable contracts

`FramePacket` is the internal image contract. Besides a BGR `uint8` image it carries source-frame index, presentation timestamp, source size, optional region/crop/track identity, and a 3×3 transform from current pixels back to source-video pixels. Geometric processors compose that transform. Consequently all model outputs can be compared in original-frame coordinates even after resizing, super-resolution, deterministic tiling, or cropping.

`PredictionRecord` is the external runner contract. It contains exactly 17 COCO keypoints, model/pipeline/experiment/source IDs, timestamps, person/crop/track IDs, source bounding box, inference time, and an explicit `original_frame` coordinate-space tag. OpenPose BODY_25 is mapped to COCO-17; HRNet and YOLO Pose already emit the COCO order.

An external runner receives:

```text
--input-artifact PATH --output-jsonl PATH
--experiment-id ID --pipeline-id ID --model-id ID --source-video-id ID
--batch-size N --shard-index I --shard-count N [--checkpoint PATH]
```

Any new model that implements this command contract can be inserted through YAML without changing the orchestrator.
Models may declare `auxiliary_checkpoints: {detector: PATH}`. The orchestrator
resolves and validates these files, fingerprints their contents, and passes
`--detector-checkpoint PATH` to HRNet. The container wrapper bind-mounts that exact
file read-only, just like the primary pose checkpoint. Both hashes enter archive
provenance and screening reports.
Containers run as the invoking user's UID/GID with writable temporary runtime
caches. This preserves user ownership of outputs and permits access to private
mounted-storage files without relying on container-root access to NFS.
The special command token `{python}` resolves to the orchestrator's active Python interpreter and is useful for the local mock runner. Real model configurations normally name their isolated environment explicitly.
Input, output, cache, and checkpoint fields are resolved relative to the YAML file. Command elements are executed verbatim from the directory in which the orchestrator was started; the supplied examples assume the repository root.

## Artifacts and recovery

The artifact key is the SHA-256 hash of the source bytes plus the validated preprocessing configuration. Full-frame constant-resolution pipelines use FFV1 in Matroska; tiled, cropped, or variable-resolution pipelines use lossless PNGs in deterministic TAR shards. A JSONL sidecar preserves frame/region/crop transforms and identity. A completed `artifact.json` is the cache commit marker.

Artifacts and result archives are written to temporary paths and renamed only after completion. Model jobs persist `PENDING → RUNNING → VALIDATING → COMPLETE` or `FAILED`. Interrupted states are recovered as failed and may be rerun. Completed jobs are reused only while their Parquet output exists. A CUDA OOM deletes the incomplete attempt as an eligible result and restarts every shard at half the batch size; logs remain available for diagnosis.

Cold materialization, per-preprocessor compute, model wall time, validation/archive time, cache hits, final batch size, retry count, GPU inventory, package versions, Git commit, and the full validated configuration are recorded in summaries or manifests.

## Adding a preprocessing operation

1. Implement a class with a unique `name` and `process(packet, context)` method in `src/football_pose/preprocessing/`.
2. Return one or more `FramePacket` objects. Use `packet.derived(...)`; pass the current-to-previous 3×3 matrix if geometry changes.
3. Add a factory to `REGISTRY` in `preprocessing/__init__.py`.
4. Add a non-visual test for output shape, `uint8` BGR type, range, non-crashing behavior, and coordinate transformation when applicable.
5. Reference it by name and parameters in YAML.

The registry is intentionally explicit: misspelled steps and unknown parameters fail before an expensive server run.

## Server preparation

The orchestrator needs the core requirements. Each model command needs its isolated dependency set and access to the repository, artifact directory, output directory, and checkpoints. With virtual environments, use the commands shown in `configs/server-three-models.yaml`. With containers, build the supplied Dockerfiles and wrap their entry points with the equivalent bind mounts and `--gpus device=...` selection.

Before a thesis-scale job:

1. Validate YAML and all checkpoint paths.
2. Run the CPU mock configuration against a short real clip.
3. Follow the one-GPU procedure in [server.md](../server.md) to run each real model on a short artifact.
4. Inspect the artifact and archive manifests.
5. Run the full experiment, preserving the YAML, result manifests, Parquet files, and runner logs.

### Shared GPU server policy

Before every GPU command, update the shared semaphore document with your name, the physical GPU IDs reserved, and the expected duration. Check availability with `nvitop` or `nvidia-smi`, then export exactly those physical IDs through `CUDA_VISIBLE_DEVICES`. The YAML `devices` lists must contain the same IDs; the orchestrator rejects any model that requests an ID outside the active reservation. Never select every GPU by default.

Use `/lyra/cache/YOUR_USERNAME/football-pose/` for regenerable artifacts and public model downloads only after the administrator has provisioned a writable user directory. Until then, use a user-owned home directory and monitor its capacity. Keep custom source footage, unique checkpoints, result Parquet files, manifests, and experiment configurations in storage that the administrator has confirmed is backed up. The container wrapper mounts an external input artifact or checkpoint explicitly, without exposing the whole shared filesystem.

The server is for validated scaling, not exploratory debugging. Run unit and CPU contract tests locally first, use the shortest practical one-GPU hardware validation, and only then reserve multiple GPUs for a full experiment. Monitor `nvitop` when available or `nvidia-smi`, plus system RAM, swap, CPU load, and storage throughout the run. Low GPU utilization with high CPU/RAM or I/O indicates that preprocessing or artifact loading is starving the model.

Jobs are bounded by per-model timeouts, containers terminate after each shard, preprocessing artifacts are atomic, and completed model archives are resumable. Preserve logs and manifests. If a large run fails, diagnose it from the smallest reproducible input rather than repeatedly debugging against the shared GPUs.

Player-presence evaluation consumes saved pitch-location archives and DFL tracking without rerunning inference. It uses one-to-one assignment with configurable metre tolerance, a boundary exclusion band, optional official/staff references, and explicit tracking/geometry coverage checks. It runs at the end of an experiment when `tracking_evaluation` is enabled, or independently through `evaluate-tracking`. Time and coordinate alignment remain explicit configuration inputs; this does not evaluate joint correctness. See [tracking evaluation](tracking-evaluation.md) for definitions and usage.

Optional [pose lifting](pose-lifting.md) associates supported 2D poses into short
sequences and applies a frozen VideoPose3D COCO-input model. It outputs a separate
Human3.6M-17 archive in pelvis-relative camera axes, with nominal metre units,
original 2D scores, interpolation masks and an audit of every skipped prediction.
It uses original-frame dimensions from artifact metadata, never the pitch-plane
homography to reconstruct above-ground joints. `pose_lifting` enables it after
inference/pitch filtering; `lift-poses` processes saved reports independently.
Its own cache, failure state and timing are separate from the 2D model jobs.
All 3D joints are inferred, and detection/presence metrics remain unchanged.
Reference-based 3D pose evaluation is still a future stage.

The separate `render-pitch-3d` command joins saved lifting and pitch-location
exports, estimates camera orientation from the source-frame homography under
declared pinhole assumptions, and creates an offline interactive HTML scene.
Missing poses/geometry remain gaps. Grounding and optional display magnification
are visualization conventions; the original relative poses and metrics stay intact.
See [3D pitch viewer](3d-pitch-viewer.md) for synchronization and coordinate details.

## Third-party model licensing

The orchestration code in this repository retains its repository license, but model implementations and weights keep their own terms. In particular, OpenPose's upstream license restricts it to academic or non-profit, non-commercial research unless another license is obtained. Confirm the applicable terms before using the server images or distributing model artifacts.
