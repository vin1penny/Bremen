# Animated 3D pitch viewer

`render-pitch-3d` exports an offline HTML viewer with animated skeletons on the
105 × 68 m pitch. Drag to orbit, shift-drag to pan, scroll to zoom, select a local
pose segment to follow, and use the timeline, frame buttons or playback-speed
selector. The default view shows only 3D poses. **Load original video** adds a
synchronized comparison panel; **3D only** hides that panel while keeping its
playback clock synchronized. No video is uploaded or embedded in the HTML.

## Implementation status — 2026-11-19

Implemented and checked locally: the viewer-stage targeted regression suite passed
132 tests with two unrelated FSRCNN checkpoint skips. Browser checks passed for
playback, synchronization, controls, mobile layout and missing frames/tails.
The demo is synthetic; no real football 3D replay has yet been verified locally.
This test total overlaps the earlier lifting-stage suite and is not additive.

## Render saved results

You need a completed lifting job plus the original run's raw predictions, saved
pitch decisions, geometry and frame metadata. The command creates missing pitch
location exports from those saved inputs; it does not run a detector or lifter.

```shell
PYTHONPATH=src .venv/bin/python -m football_pose render-pitch-3d /path/to/summary.json \
  --output-root experiment-output/pitch-3d \
  --start-seconds 0 --duration-seconds 30
```

It accepts an experiment summary or football screening report with embedded
lifting results. If lifting was run separately, pass its `lifting-*.json` as the
main argument instead, or use `--lifting-report /path/to/lifting-INDEX.json` along
with the original report. The original report must still be accessible. Optional
`--model yolo26-pose` and `--method baseline` restrict a suite to one result.
The default preview is 30 seconds, with a maximum of 300 seconds per export.
These bounds limit exported scene size; input archives are still read for joins.

Open the printed `viewer.html` in a browser. Copying this one file is sufficient
for the 3D replay. For comparison, select the corresponding original video from
the local device. The browser checks its dimensions and reports filename/size
matches, but does **not** verify its SHA-256. The expected name/hash are displayed.
If a trimmed copy is deliberately used, adjust **Video offset (s)** so that:

```text
source timestamp = browser video currentTime + video offset
```

The initial offset is recovered from the original video's first decoded timestamp
when available. The source clock drives 3D-only playback; the video's clock drives
both panels after loading. Unsupported browser video codecs produce a visible
error. A browser-compatible copy must retain the correct dimensions and timing.

Each result contains `viewer.html` and `scene.json`; `pitch-viewers.json` links all
rendered jobs and records skipped jobs and reasons. Scene data includes source
hashes, original prediction indices, local segment identities, camera estimates,
grounding translations, frame-level exclusions and rendering-code hashes.
Original prediction archives and detection/evaluation counts remain unchanged.

## How the skeletons reach the pitch

1. Join each lifted pose to the same raw prediction and its estimated player
   location. Raw archive hash, frame-metadata hash, source identity, identifiers,
   timestamps, units and skeleton order must agree. Ground positions come from
   the pose model's saved pitch projection, not reference tracking data.
2. Estimate camera orientation from that source frame's pitch homography. The
   stored image-to-pitch-centimetre transform is inverted into a pitch-metre-to-image
   transform. Under a centred principal point, equal focal lengths and zero skew,
   orthogonality/equal-norm constraints estimate focal length; alternatively supply
   `--focal-length-px` in original-image pixels. This remains an assumed pinhole
   camera without lens-distortion correction. Planar pose recovery and
   orthogonalization follow the construction described in the
   [OpenCV homography tutorial](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html).
   Unobservable, inconsistent, wrong-depth and poor-reprojection fits are rejected.
3. Rotate pelvis-relative camera vectors into pitch axes with the recovered
   rotation's transpose. Do not apply a ground-plane homography directly to
   elevated joints. Global camera translation is not applied to these relative
   vectors.
4. Place the feet at the estimated ground anchor. Two-ankle anchors use the foot
   midpoint; a single-ankle anchor uses the contributing foot. Bounding-box or
   centroid anchors use an explicitly labelled approximate foot midpoint.
   Translate vertically until the lowest inferred foot touches the ground.

The relative joint geometry is preserved, but **grounding removes airborne height**.
This viewer cannot validate jumping, true foot contact, calibrated body dimensions
or global 3D accuracy. The lifted body scale and camera calibration remain estimates.
Camera estimates share the original pitch fit across preprocessing conditions;
they are not refitted to make each method's skeletons appear better.

The **Skeleton size** control defaults to 1×. Optional 2×/4× display scaling makes
distant skeletons legible; it is explicitly labelled and never changes the exported
coordinates. Colours identify local temporal segments, not teams or confirmed
player identities. No smoothing or interpolation invents motion between exported
source samples.

## Missing evidence stays visible

Missing lifted poses, rejected cameras and excluded ground locations produce no
displayed skeleton. Counts show displayed / lifted / raw predictions; the status
line explains exclusions. Existing fallback pitch fits remain labelled as fallback.
Temporal span support is shown separately and is not a confidence score.

When the original video is accessible at export, its frame clock is decoded to
recover zero-detection frames omitted by crop artifacts, including an empty tail.
If it is unavailable, the requested time window remains visible and unknown gaps
and tails have no skeletons; the viewer states that the full source clock was not
recovered. It never freezes the last pose through those intervals.

The local synthetic demonstration under `experiment-output/pose-3d-viewer-demo/`
is only a viewer/control test. It contains deliberately generated motion and a
matching synthetic video, not results from the football experiments.
