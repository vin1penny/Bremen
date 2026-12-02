# Player-presence evaluation against DFL tracking

This final pipeline stage asks whether a pose prediction corresponds to a tracked
player. It measures spatial player presence, **not joint accuracy or 3D pose
quality**. It consumes saved original-frame ground anchors and pitch homographies;
no model inference is needed to evaluate an existing report.

## Counts and matching

| Output | Definition |
| --- | --- |
| `correctly_predicted_players` | Interior tracked players assigned one prediction within the distance tolerance. |
| `missed_players` | Eligible interior tracked players without such an assignment, including frames with zero predictions. |
| `hallucinations` | Remaining interior predictions after boundary, non-player and duplicate exclusions. |
| `matched_boundary_players` | Tracked boundary players with a matching prediction, reported separately from primary counts. |
| `ignored_boundary_predictions` / `ignored_boundary_players` | Predictions/references excluded by the boundary policy, including matched boundary players. |
| `ignored_non_players` | Predictions associated with independently supplied official/staff positions. |

Counts represent **player-frame or prediction-frame occurrences**, not unique
players over the sequence. One tracked player can contribute once in every frame.
Precision is `correct / (correct + hallucinations)`; recall is
`correct / (correct + missed)`. Undefined ratios are null, never fabricated zeros.

Positions are compared in pitch metres using Euclidean distance. A gated Hungarian
assignment maximises the number of valid one-to-one matches, then minimises total
distance. Players and known non-players participate in the same assignment, so a
prediction exactly on a known referee is not preferentially credited to a nearby
player. Remaining predictions near a known official are also excluded. Residual
duplicate player predictions count as hallucinations; duplicates already removed
by the pipeline's overlap suppression remain excluded and are reported separately.

The initial **2 m matching tolerance** accommodates imperfect pitch calibration,
tracking locations and ankle/bounding-box ground anchors. It is configurable and
has not yet been validated for this footage. Use identical settings for all models
and methods, and compare sensitivity to plausible tolerances before interpreting
small differences. A larger tolerance can also accept incorrect nearby detections.

## Boundaries, referees and coaches

A configurable **2 m band on both sides of all four pitch boundaries** avoids
automatically treating sideline staff, coaches, substitutes and assistant referees
as hallucinations. Matching is attempted before excluding ambiguous boundary
predictions, allowing a projection slightly outside the field to find a real
player. Reference players inside the boundary band are excluded from the primary
counts whether detected or missed; their successful matches are reported separately.
Thus the primary recall population does not depend on a model's predictions.
Predictions farther outside the field are excluded as outside-pitch detections.

The sample's tracking positions contain players and the ball, but no referee
positions. Referee names/IDs in match metadata are insufficient to locate them.
The importer accepts referee/coach tracks if present in DFL positions and supports
an optional CSV of independently obtained non-player positions:

```csv
timestamp_utc,person_id,role,pitch_x_m,pitch_y_m
2025-01-01T00:00:00+00:00,official-1,referee,50,30
```

Allowed roles are `referee`, `assistant_referee`, `coach`, `other_official`.
CSV coordinates already use the pipeline's corner origin and pitch axes, in metres;
they are not transformed using the DFL axis settings. IDs must not collide with
DFL tracking identities. Without independent non-player positions, an on-field
referee can still enter the `hallucinations` count. The report records this
limitation and whether any non-player reference was available. Even with references,
close overlapping people cannot always be distinguished by position alone.

## Reference integrity and coverage

The DFL XML importer streams the file and retains only the requested time window,
with a small interpolation margin. It reads player identity/team from match
information, separates the ball, validates match and pitch identity, and selects
one `GameSection`. `Frame.T` supplies timezone-aware timestamps; `Frame.N` is not
assumed to equal video frame index. `Frame.M` is not a confidence score.

DFL centred coordinates become the current 105 × 68 m corner-based pitch template
using explicitly configured axis signs. Interpolation is linear between samples
at most 0.12 s apart by default. There is no extrapolation outside a person's track.
Each scored frame must have exactly `expected_player_count` tracked players
(default **22, including goalkeepers and players outside the camera view**).
This rejects partial tracking, including leading/trailing per-person dropouts,
instead of turning missing references into hallucinations. A substitution remains
evaluable when replacement coverage is complete. For dismissals or other changes
in active player count, evaluate separate constant-count intervals with the correct
setting; do not lower the count simply to hide missing tracking.

Only reference players whose ground positions project into the source frame are
eligible. This is a geometric field of view check; it does not establish visibility
through occlusions. Missing/invalid pitch geometry, fallback geometry (unless
explicitly allowed), tracking gaps and incomplete player coverage produce
unevaluable frames. Unreliable projected anchors are also reported separately.
Always read `evaluated_frames / total_frames` and exclusions alongside the counts.

The full source frame clock includes frames with no detections or crops. The
evaluator uses an explicit `frames_jsonl`, or complete saved artifact metadata.
If crops omitted frames, it recovers timestamps/dimensions from the source video
once and caches that metadata; it creates no video or visualisation. An external
frame clock contains `frame_index`, `timestamp_seconds`, `source_width`, and
`source_height` on every JSONL row and must describe the same source as the report.

## Running and outputs

Install `requirements/evaluation.txt` in the existing environment. Copy the
[`tracking_evaluation` example](../configs/tracking-evaluation.example.yaml) into
the experiment YAML to evaluate automatically after the models finish, or use
it separately for saved `summary.json` / football `screening.json` reports:

```bash
PYTHONPATH=src python -m football_pose evaluate-tracking path/to/summary.json \
  --config configs/my-tracking-evaluation.yaml \
  --output-root experiment-output/tracking-evaluation
```

The example is disabled until the time origin, game section and coordinate
orientation are supplied. This implementation does not assume an alignment for
the current example footage. The time mapping is
`tracking UTC = video_start_utc + timestamp_seconds × time_scale`.

Each evaluated job writes `summary.json`, `prediction-matches.csv`,
`player-matches.csv` and `frame-metrics.csv`, including assignments, distances,
exclusions and reasons. The dedicated command also writes `evaluation.json` and
`comparison.csv`. Automatic evaluation appears in the experiment summary and
football screening comparison. Evaluation failures remain separate from successful
inference jobs and never become zero scores.

Reference windows and outputs are cached using input hashes and evaluation settings.
Changing tolerances reevaluates saved locations without rerunning models. Use the
dedicated command for existing experiments: ordinary pipeline execution after a
code upgrade can have different inference cache IDs. Raw predictions and old
reports remain unchanged; caches/results contain only derived local data.
