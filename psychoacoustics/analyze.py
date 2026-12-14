"""Run the study measurements and write the tables used for later statistics."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from psychoacoustics.features import analyze_file, measure_loudness, outcome_column_names

CONDITIONS = ("sum", "no_ref", "with_ref", "practice", "other")

METADATA_COLUMNS = (
    "filename",
    "path",
    "condition",
    "engineer_id",
    "tags",
    "is_baseline",
    "source_sample_rate_hz",
    "channel_count",
    "duration_s",
    "integrated_loudness_lufs_before",
    "applied_gain_db",
    "integrated_loudness_lufs_after",
    "warnings",
)


@dataclass
class TrackRequest:
    path: str
    condition: str
    engineer_id: str = ""
    tags: str = ""
    is_baseline: bool = False

    def validate(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(
                f"{self.path}: condition must be one of {', '.join(CONDITIONS)}."
            )
        if not Path(self.path).is_file():
            raise ValueError(f"Audio file not found: {self.path}")


@dataclass
class AnalysisResult:
    wide_csv: Path
    long_csv: Path
    descriptives_csv: Path
    figure_dir: Path
    rows: list[dict[str, object]]


def _gain_for(loudness: float, target: float) -> float:
    if not np.isfinite(loudness) or not np.isfinite(target):
        return 0.0
    return float(target - loudness)


def run_analysis(tracks: list[TrackRequest], output_dir: str | Path) -> AnalysisResult:
    if not tracks:
        raise ValueError("Add at least one audio file.")
    for track in tracks:
        track.validate()
    baselines = [track for track in tracks if track.is_baseline]
    if len(baselines) != 1:
        raise ValueError("Mark exactly one file as the unprocessed-sum baseline.")
    baseline = baselines[0]
    if baseline.condition != "sum":
        raise ValueError("The baseline file must be tagged condition 'sum'.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    target_loudness, _duration = measure_loudness(baseline.path)
    if not np.isfinite(target_loudness):
        raise ValueError("The baseline has no measurable integrated loudness.")

    rows: list[dict[str, object]] = []
    baseline_values: dict[str, float] | None = None
    # Analyze the baseline first so deviations can be attached in one pass.
    ordered = [baseline] + [track for track in tracks if track is not baseline]
    for track in ordered:
        gain_db = 0.0 if track.is_baseline else _gain_for(measure_loudness(track.path)[0], target_loudness)
        features = analyze_file(track.path, gain_db)
        row: dict[str, object] = {
            "filename": Path(track.path).name,
            "path": str(Path(track.path).resolve()),
            "condition": track.condition,
            "engineer_id": track.engineer_id.strip(),
            "tags": track.tags.strip(),
            "is_baseline": int(track.is_baseline),
            "source_sample_rate_hz": features.source_sample_rate_hz,
            "channel_count": features.channel_count,
            "duration_s": round(features.duration_s, 3),
            "integrated_loudness_lufs_before": features.integrated_loudness_lufs_before,
            "applied_gain_db": features.applied_gain_db,
            "integrated_loudness_lufs_after": features.integrated_loudness_lufs_after,
            "warnings": " | ".join(features.warnings),
        }
        for name in outcome_column_names():
            value = float(features.values[name])
            row[name] = value
            if track.is_baseline:
                row[f"{name}__dev"] = 0.0
            elif baseline_values is None or not np.isfinite(value) or not np.isfinite(baseline_values[name]):
                row[f"{name}__dev"] = float("nan")
            else:
                row[f"{name}__dev"] = value - baseline_values[name]
        if track.is_baseline:
            baseline_values = {name: float(features.values[name]) for name in outcome_column_names()}
        rows.append(row)

    wide_csv = output / "features.csv"
    long_csv = output / "features_long.csv"
    descriptives_csv = output / "descriptives.csv"
    _write_wide(wide_csv, rows)
    _write_long(long_csv, rows)
    _write_descriptives(descriptives_csv, rows)
    return AnalysisResult(wide_csv, long_csv, descriptives_csv, figure_dir, rows)


def _write_wide(path: Path, rows: list[dict[str, object]]) -> None:
    outcome = outcome_column_names()
    fieldnames = list(METADATA_COLUMNS) + outcome + [f"{name}__dev" for name in outcome]
    _write_rows(path, fieldnames, rows)


def _write_long(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "filename",
        "condition",
        "engineer_id",
        "tags",
        "is_baseline",
        "variable",
        "value",
        "deviation_from_sum",
    ]
    long_rows = []
    for row in rows:
        for name in outcome_column_names():
            long_rows.append(
                {
                    "filename": row["filename"],
                    "condition": row["condition"],
                    "engineer_id": row["engineer_id"],
                    "tags": row["tags"],
                    "is_baseline": row["is_baseline"],
                    "variable": name,
                    "value": row[name],
                    "deviation_from_sum": row[f"{name}__dev"],
                }
            )
    _write_rows(path, fieldnames, long_rows)


def _write_descriptives(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = ["variable", "condition", "n", "mean", "sd", "median"]
    summary: list[dict[str, object]] = []
    conditions = []
    for row in rows:
        if row["condition"] not in conditions:
            conditions.append(row["condition"])
    for name in outcome_column_names():
        for condition in conditions:
            values = [
                float(row[name])
                for row in rows
                if row["condition"] == condition and np.isfinite(float(row[name]))
            ]
            array = np.asarray(values, dtype=np.float64)
            summary.append(
                {
                    "variable": name,
                    "condition": condition,
                    "n": int(array.size),
                    "mean": float(np.mean(array)) if array.size else "",
                    "sd": float(np.std(array, ddof=1)) if array.size > 1 else "",
                    "median": float(np.median(array)) if array.size else "",
                }
            )
    _write_rows(path, fieldnames, summary)


def _write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            prepared = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, float):
                    prepared[key] = "" if not np.isfinite(value) else f"{value:.6g}"
                else:
                    prepared[key] = value
            writer.writerow(prepared)
