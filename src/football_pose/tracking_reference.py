"""Streaming DFL positions reader and bounded interpolation of player/official tracks."""
from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import pyarrow as pa
import pyarrow.parquet as pq

from football_pose.artifacts import sha256_file, stable_hash
from football_pose.jobs import atomic_write_json
from football_pose.pitch_filter import _write_parquet
from football_pose.tracking_config import TrackingEvaluationConfig


SCHEMA = pa.schema([
    ("person_id", pa.string()), ("team_id", pa.string()), ("role", pa.string()),
    ("timestamp", pa.float64()), ("x_m", pa.float64()), ("y_m", pa.float64()),
])
NON_PLAYER_ROLES = {"referee", "assistant_referee", "coach", "other_official"}


def utc_seconds(value: str) -> float:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Tracking timestamp needs a timezone: {value}")
    return parsed.timestamp()


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Tracking coordinates must be finite")
    return number


def match_metadata(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    general = next((el for el in root.iter() if _tag(el) == "General"), None)
    environment = next((el for el in root.iter() if _tag(el) == "Environment"), None)
    if general is None or environment is None:
        raise ValueError("DFL match information requires General and Environment")
    people = {}
    for team in (el for el in root.iter() if _tag(el) == "Team"):
        for person in team.iter():
            if _tag(person) == "Player":
                people[person.attrib["PersonId"]] = (team.attrib["TeamId"], "player")
            elif _tag(person) == "Trainer":
                people[person.attrib["PersonId"]] = (team.attrib["TeamId"], "coach")
    for person in (el for el in root.iter() if _tag(el) == "Referee"):
        people[person.attrib["PersonId"]] = ("officials", "referee")
    length = _finite(environment.attrib["PitchX"])
    width = _finite(environment.attrib["PitchY"])
    if length <= 0 or width <= 0:
        raise ValueError("Pitch dimensions must be positive")
    return {"match_id": general.attrib["MatchId"], "length_m": length, "width_m": width,
            "people": people}


def read_dfl_window(config: TrackingEvaluationConfig, start: float, end: float) -> tuple[list[dict], dict]:
    """Retain only the requested time window; do not load the full match XML tree."""
    metadata = match_metadata(config.match_information)
    rows = []
    current = None
    parent = None
    seen_section = False
    unknown = set()
    for event, element in ET.iterparse(config.positions, events=("start", "end")):
        tag = _tag(element)
        if event == "start" and tag == "PitchSize":
            size = (_finite(element.attrib["X"]), _finite(element.attrib["Y"]))
            if size != (metadata["length_m"], metadata["width_m"]):
                raise ValueError("DFL positions and match information have different pitch dimensions")
        elif event == "start" and tag == "FrameSet":
            current = element.attrib.copy()
            parent = element
            if current.get("MatchId") != metadata["match_id"]:
                raise ValueError("DFL positions and match information refer to different matches")
            seen_section |= current.get("GameSection") == config.game_section
        elif event == "end" and tag == "Frame":
            if current is not None and current.get("GameSection") == config.game_section:
                person_id = current.get("PersonId")
                identity = metadata["people"].get(person_id)
                if identity is not None:
                    timestamp = utc_seconds(element.attrib["T"])
                    if start <= timestamp <= end:
                        team_id, role = identity
                        if role == "player" and current.get("TeamId") != team_id:
                            raise ValueError("Player team differs between tracking and match information")
                        x, y = _finite(element.attrib["X"]), _finite(element.attrib["Y"])
                        if config.tracking_origin == "corner":
                            x -= metadata["length_m"] / 2
                            y -= metadata["width_m"] / 2
                        rows.append({"person_id": person_id, "team_id": team_id, "role": role,
                                     "timestamp": timestamp,
                                     "x_m": config.x_direction * x + metadata["length_m"] / 2,
                                     "y_m": config.y_direction * y + metadata["width_m"] / 2})
                elif current.get("TeamId") != "BALL":
                    unknown.add(person_id)
            element.clear()
            if parent is not None:
                parent.remove(element)
        elif event == "end" and tag == "FrameSet":
            element.clear()
            current = parent = None
    if not seen_section:
        raise ValueError(f"No DFL tracking section {config.game_section!r}")
    if unknown:
        raise ValueError(f"Tracking contains people absent from the match roster: {sorted(unknown)}")
    if config.non_player_positions is not None:
        known_ids = {row["person_id"] for row in rows} | {
            pid for pid, (_, role) in metadata["people"].items() if role == "player"
        }
        with config.non_player_positions.open(newline="") as stream:
            for row in csv.DictReader(stream):
                timestamp = utc_seconds(row["timestamp_utc"])
                if row["role"] not in NON_PLAYER_ROLES:
                    raise ValueError("Non-player references must have an official/staff role")
                if row["person_id"] in known_ids:
                    raise ValueError("Non-player reference ID collides with a DFL track")
                if start <= timestamp <= end:
                    rows.append({"person_id": row["person_id"], "team_id": "officials",
                                 "role": row["role"], "timestamp": timestamp,
                                 "x_m": _finite(row["pitch_x_m"]), "y_m": _finite(row["pitch_y_m"])})
    metadata.pop("people")
    return rows, metadata


@dataclass
class TrackingReference:
    tracks: dict[str, list[dict]]
    times: dict[str, list[float]]
    metadata: dict[str, Any]
    provenance: dict[str, Any]

    @classmethod
    def from_rows(cls, rows: list[dict], metadata: dict, provenance: dict | None = None):
        tracks = {}
        for row in rows:
            tracks.setdefault(row["person_id"], []).append(row)
        for samples in tracks.values():
            samples.sort(key=lambda row: row["timestamp"])
            if len({row["timestamp"] for row in samples}) != len(samples):
                raise ValueError("Duplicate tracking timestamps for one person")
            if len({(row["role"], row["team_id"]) for row in samples}) != 1:
                raise ValueError("A tracking identity changes role/team within the selected section")
        return cls(tracks, {pid: [row["timestamp"] for row in samples] for pid, samples in tracks.items()},
                   metadata, provenance or {})

    def at(self, timestamp: float, max_gap: float, expected_players: int | None = None) -> tuple[list[dict], list[dict], bool]:
        players, non_players = [], []
        gap = False
        for pid, samples in self.tracks.items():
            times = self.times[pid]
            index = bisect_left(times, timestamp)
            exact = next((i for i in (index, index - 1)
                          if 0 <= i < len(times) and abs(times[i] - timestamp) <= 1e-6), None)
            if exact is not None:
                row = samples[exact].copy()
            elif 0 < index < len(times):
                before, after = samples[index - 1], samples[index]
                delta = after["timestamp"] - before["timestamp"]
                if delta > max_gap + 1e-6:
                    gap |= before["role"] == "player"
                    continue
                weight = (timestamp - before["timestamp"]) / delta
                row = {**before, "timestamp": timestamp,
                       "x_m": before["x_m"] + weight * (after["x_m"] - before["x_m"]),
                       "y_m": before["y_m"] + weight * (after["y_m"] - before["y_m"])}
            else:
                continue  # No extrapolation through substitutions or outside the data window.
            (players if row["role"] == "player" else non_players).append(row)
        # Per-person range endpoints alone cannot establish substitutions vs dropouts.
        # The evaluator requires the configured active-player count before scoring.
        missing = gap or not players or (expected_players is not None and len(players) != expected_players)
        return players, non_players, missing


def load_reference(config: TrackingEvaluationConfig, start: float, end: float) -> TrackingReference:
    padding = config.max_interpolation_gap_seconds
    provenance = {
        "positions_sha256": sha256_file(config.positions),
        "match_information_sha256": sha256_file(config.match_information),
        "non_player_sha256": sha256_file(config.non_player_positions) if config.non_player_positions else None,
        "implementation_sha256": sha256_file(Path(__file__)),
        "section": config.game_section, "window": [start - padding, end + padding],
        "origin": config.tracking_origin, "x_direction": config.x_direction, "y_direction": config.y_direction,
    }
    directory = config.cache_root / stable_hash(provenance)[:20]
    parquet, manifest = directory / "reference.parquet", directory / "manifest.json"
    if parquet.is_file() and manifest.is_file():
        import json
        data = json.loads(manifest.read_text())
        rows, metadata = pq.read_table(parquet).to_pylist(), data["metadata"]
    else:
        try:
            rows, metadata = read_dfl_window(config, start - padding, end + padding)
        except ET.ParseError as error:
            raise ValueError(f"Malformed tracking/match XML: {error}") from error
        if not any(row["role"] == "player" for row in rows):
            raise ValueError("No tracked players overlap the configured evaluation time window")
        # Validate before publishing a cache completion marker.
        TrackingReference.from_rows(rows, metadata)
        _write_parquet(rows, SCHEMA, parquet)
        atomic_write_json(manifest, {"provenance": provenance, "metadata": metadata, "rows": len(rows)})
    return TrackingReference.from_rows(rows, metadata, provenance)
