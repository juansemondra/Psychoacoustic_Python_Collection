"""Checks the measures on tones whose answers are known."""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from psychoacoustics.analyze import TrackRequest, run_analysis
from psychoacoustics.plots import write_figures


def write_wav(path: Path, left: np.ndarray, right: np.ndarray, sample_rate: int = 48000) -> None:
    pcm_l = np.clip(left, -1, 1)
    pcm_r = np.clip(right, -1, 1)
    interleaved = np.column_stack([pcm_l, pcm_r]).reshape(-1)
    pcm = (interleaved * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def tone(frequency: float, seconds: float = 2.0, amplitude: float = 0.2, sample_rate: int = 48000) -> np.ndarray:
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float64)


def main() -> None:
    folder = ROOT / "workspace" / "synthetic"
    left = tone(1000, amplitude=0.2)
    quiet = tone(1000, amplitude=0.1)
    higher = tone(2000, amplitude=0.2)
    write_wav(folder / "sum.wav", left, left)
    write_wav(folder / "no_ref_01.wav", quiet, quiet)
    write_wav(folder / "with_ref_01.wav", higher, np.zeros_like(higher))

    result = run_analysis(
        [
            TrackRequest(str(folder / "sum.wav"), "sum", engineer_id="", tags="synthetic", is_baseline=True),
            TrackRequest(str(folder / "no_ref_01.wav"), "no_ref", engineer_id="E1", tags="", is_baseline=False),
            TrackRequest(str(folder / "with_ref_01.wav"), "with_ref", engineer_id="E2", tags="", is_baseline=False),
        ],
        ROOT / "workspace" / "synthetic_output",
    )
    write_figures(result.rows, result.figure_dir)
    by_name = {row["filename"]: row for row in result.rows}
    baseline = by_name["sum.wav"]
    matched = by_name["no_ref_01.wav"]
    panned = by_name["with_ref_01.wav"]

    assert abs(float(baseline["spectral_centroid_hz"]) - 1000) < 40, baseline["spectral_centroid_hz"]
    assert abs(float(baseline["spectral_rolloff_85_hz"]) - 1000) < 50, baseline["spectral_rolloff_85_hz"]
    assert abs(float(baseline["crest_factor_100ms_db"]) - 3.01) < 0.4, baseline["crest_factor_100ms_db"]
    assert abs(float(baseline["lr_balance_db"])) < 0.5, baseline["lr_balance_db"]
    assert abs(float(baseline["panning_centroid"])) < 0.15, baseline["panning_centroid"]
    band_values = {name: float(baseline[name]) for name in baseline if str(name).startswith("band_db_")}
    assert max(band_values, key=band_values.get) == "band_db_1000", band_values

    assert 4.0 < float(matched["applied_gain_db"]) < 8.0, matched["applied_gain_db"]
    assert abs(float(matched["spectral_centroid_hz__dev"])) < 40, matched["spectral_centroid_hz__dev"]

    assert 1800 < float(panned["spectral_centroid_hz"]) < 2200, panned["spectral_centroid_hz"]
    assert float(panned["panning_centroid"]) < -0.5, panned["panning_centroid"]
    assert float(panned["lr_balance_db"]) < -20, panned["lr_balance_db"]
    assert abs(float(panned["ms_ratio_db"])) < 3, panned["ms_ratio_db"]
    assert result.wide_csv.is_file() and result.long_csv.is_file() and result.descriptives_csv.is_file()
    assert (result.figure_dir / "spectral_centroid_hz.png").is_file()
    assert (result.figure_dir / "00_deviation_overview.png").is_file()
    print("ok")
    print("sum centroid", round(float(baseline["spectral_centroid_hz"]), 2))
    print("quiet gain dB", round(float(matched["applied_gain_db"]), 2))
    print("left pan", round(float(panned["panning_centroid"]), 3))


if __name__ == "__main__":
    main()
