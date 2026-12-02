# TODOS

## Evaluation

### Validate football-reference alignment and add 3D pose-evaluation metrics

**What:** Align the football reference data and define valid pose-error metrics.
COCO OKS/AP evaluation and tracking-based player-presence matching already exist;
player-relative 3D reference comparison is still pending. Choose 3D metrics only
after the joint definitions, root, axes, units and synchronization are established.

**Why:** The thesis needs quantitative comparisons between raw and preprocessed inputs across OpenPose, HRNet-W32, and YOLO Pose.

**Context:** Canonical COCO-17 predictions and optional frozen VideoPose3D lifting
now produce auditable 2D and pelvis-relative 3D archives. The author confirmed
player-relative reference coordinates; their remaining conventions are unknown.
The 3D viewer adds estimated pitch placement for qualitative inspection, not
ground truth. Keep missing detections, lifting exclusions and absent/unaligned
reference data distinguishable. Do not report inferred joints as detected joints
or treat a successful replay as an accuracy result.

- [ ] Run lifting on completed real football model/processing results; retain coverage, exclusion reasons and timings.
- [ ] Generate synchronized real 3D/source-video comparisons and inspect identity breaks, missing joints and calibration failures.
- [ ] Confirm reference skeleton, root, orientation, units, timestamps and player mapping.
- [ ] Define and implement the declared 3D comparison/alignment protocol; report coverage alongside errors.
- [ ] Validate tracking-reference time/coordinate alignment for correctly predicted players, missed players and hallucinations.

**Effort:** L
**Priority:** P2
**Depends on:** Stable canonical prediction schema and validated experiment archives
**Reference evaluation depends on:** Exact DFL/Werder keypoint format and time/player alignment; camera calibration only where required by the chosen comparison protocol. Lifting and viewer runs can proceed independently.

## Completed

- [x] Frozen player-relative pose lifting, support masks, skip audit, independent caching/timing and saved-report CLI (2026-11-19). [Documentation](docs/pose-lifting.md).
- [x] Offline animated 3D pitch viewer with original-video synchronization, orbit/zoom, frame stepping and explicit geometry/grounding assumptions (2026-11-19). [Documentation](docs/3d-pitch-viewer.md).
- [x] Local software validation: latest targeted suite 132 passed, two FSRCNN checkpoint skips; synthetic browser controls/synchronization/gap checks passed. Real football 3D validation remains open.
