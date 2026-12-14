"""Feature extraction on a finished stereo mix.

Every mix is gain-matched to the unprocessed sum with ITU-R BS.1770
integrated loudness. The gain is a single scalar. Nothing is limited
or clipped. Spectral and amplitude measures are then taken on that
gain-matched signal.

Spectral measures use Essentia frame by frame on the mid signal
(L+R)/2 and are averaged across frames, so they describe the whole
file rather than one moment. Spatial measures use both channels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import essentia.standard as es

SAMPLE_RATE = 48000
FRAME_SIZE = 4096
HOP_SIZE = 2048
OCTAVE_CENTERS_HZ = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
PAN_EDGES = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
PAN_FRACTION_NAMES = (
    "pan_energy_frac_hard_left",
    "pan_energy_frac_left",
    "pan_energy_frac_center",
    "pan_energy_frac_right",
    "pan_energy_frac_hard_right",
)


def octave_edges_hz() -> list[float]:
    edges = [OCTAVE_CENTERS_HZ[0] / np.sqrt(2)]
    for center in OCTAVE_CENTERS_HZ:
        edges.append(float(center * np.sqrt(2)))
    return edges


def spectral_column_names() -> list[str]:
    names = [
        "spectral_centroid_hz",
        "spectral_spread_hz",
        "spectral_skewness",
        "spectral_kurtosis",
        "spectral_entropy",
        "spectral_rolloff_85_hz",
        "spectral_rolloff_95_hz",
    ]
    return names


def dynamic_column_names() -> list[str]:
    return [
        "crest_factor_100ms_db",
        "crest_factor_1s_db",
        "lra_lu",
        "momentary_loudness_std_lu",
        "amplitude_centroid",
        "amplitude_spread",
        "amplitude_skewness",
        "amplitude_kurtosis",
    ]


def band_column_names() -> list[str]:
    return [f"band_db_{center}" for center in OCTAVE_CENTERS_HZ]


def spatial_column_names() -> list[str]:
    names = [
        "lr_balance_db",
        "ms_ratio_db",
        "panning_centroid",
        "panning_spread",
        *PAN_FRACTION_NAMES,
    ]
    for center in OCTAVE_CENTERS_HZ:
        names.append(f"panning_centroid_{center}")
        names.append(f"panning_spread_{center}")
    return names


def outcome_column_names() -> list[str]:
    return [
        *spectral_column_names(),
        *dynamic_column_names(),
        *band_column_names(),
        *spatial_column_names(),
    ]


@dataclass
class TrackFeatures:
    source_sample_rate_hz: float
    channel_count: int
    duration_s: float
    integrated_loudness_lufs_before: float
    applied_gain_db: float
    integrated_loudness_lufs_after: float
    values: dict[str, float]
    warnings: list[str] = field(default_factory=list)


def _as_stereo(audio: np.ndarray, channel_count: int) -> tuple[np.ndarray, list[str]]:
    warnings: list[str] = []
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
        channel_count = 1
    if channel_count < 1:
        channel_count = 1 if audio.shape[1] == 1 else audio.shape[1]
    if channel_count == 1 or audio.shape[1] == 1:
        mono = audio[:, 0]
        audio = np.column_stack([mono, mono])
        warnings.append("Mono file duplicated to stereo. Spatial measures describe a centered image.")
        return np.ascontiguousarray(audio, dtype=np.float32), warnings
    if audio.shape[1] > 2:
        warnings.append("More than two channels. Only the first two are used.")
        audio = audio[:, :2]
    return np.ascontiguousarray(audio, dtype=np.float32), warnings


def load_stereo(path: str) -> tuple[np.ndarray, float, int, list[str]]:
    audio, sample_rate, channels, _md5, _bit_rate, _codec = es.AudioLoader(filename=str(path))()
    audio = np.asarray(audio, dtype=np.float32)
    warnings: list[str] = []
    audio, stereo_warnings = _as_stereo(audio, int(channels))
    warnings.extend(stereo_warnings)
    return audio, float(sample_rate), int(channels), warnings


def resample_stereo(audio: np.ndarray, source_rate: float, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    if abs(source_rate - target_rate) < 1.0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    resampler = es.Resample(inputSampleRate=float(source_rate), outputSampleRate=float(target_rate), quality=0)
    left = np.asarray(resampler(np.ascontiguousarray(audio[:, 0], dtype=np.float32)), dtype=np.float32)
    right = np.asarray(resampler(np.ascontiguousarray(audio[:, 1], dtype=np.float32)), dtype=np.float32)
    length = min(len(left), len(right))
    return np.ascontiguousarray(np.column_stack([left[:length], right[:length]]), dtype=np.float32)


def integrated_loudness(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[float, float, np.ndarray]:
    momentary, _short_term, integrated, loudness_range = es.LoudnessEBUR128(
        sampleRate=float(sample_rate), hopSize=0.1, startAtZero=True
    )(np.ascontiguousarray(audio, dtype=np.float32))
    momentary = np.asarray(momentary, dtype=np.float64)
    return float(integrated), float(loudness_range), momentary


def apply_gain_db(audio: np.ndarray, gain_db: float) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return audio
    gain = float(10.0 ** (gain_db / 20.0))
    return np.ascontiguousarray(audio * np.float32(gain), dtype=np.float32)


def _safe_db(power: float) -> float:
    if not np.isfinite(power) or power <= 0:
        return float("nan")
    return float(10.0 * np.log10(power))


def _ratio_db(numerator: float, denominator: float, cap: float = 120.0) -> float:
    """10·log10(numerator/denominator), capped when one side is silent."""
    if numerator <= 0 and denominator <= 0:
        return float("nan")
    if numerator <= 0:
        return -cap
    if denominator <= 0:
        return cap
    return float(np.clip(10.0 * np.log10(numerator / denominator), -cap, cap))


def _crest_db(channel: np.ndarray, window: int) -> float:
    if window < 1 or len(channel) < window:
        window = max(len(channel), 1)
    usable = len(channel) - (len(channel) % window)
    if usable < window:
        return float("nan")
    frames = channel[:usable].reshape(-1, window)
    peak = np.max(np.abs(frames), axis=1)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    valid = rms > 1e-5
    if not np.any(valid):
        return float("nan")
    crest = peak[valid] / rms[valid]
    return float(np.mean(20.0 * np.log10(crest)))


def _amplitude_shape(mid: np.ndarray) -> tuple[float, float, float, float]:
    samples = np.ascontiguousarray(mid, dtype=np.float32)
    if len(samples) > 2_000_000:
        step = int(np.ceil(len(samples) / 2_000_000))
        samples = np.ascontiguousarray(samples[::step], dtype=np.float32)
    moments = es.CentralMoments(mode="sample")(samples)
    spread, skewness, kurtosis = es.DistributionShape()(moments)
    variance = float(spread)
    std = float(np.sqrt(variance)) if np.isfinite(variance) and variance >= 0 else float("nan")
    return float(np.mean(samples)), std, float(skewness), float(kurtosis)


def _spectral_and_bands(mid: np.ndarray, sample_rate: int) -> dict[str, float]:
    frame_size = FRAME_SIZE
    hop = HOP_SIZE
    window = es.Windowing(type="hann", size=frame_size, normalized=False)
    spectrum = es.Spectrum(size=frame_size)
    centroid = es.Centroid(range=sample_rate / 2.0)
    moments_algo = es.CentralMoments(range=sample_rate / 2.0, mode="pdf")
    shape = es.DistributionShape()
    rolloff_85 = es.RollOff(cutoff=0.85, sampleRate=float(sample_rate))
    rolloff_95 = es.RollOff(cutoff=0.95, sampleRate=float(sample_rate))
    entropy = es.Entropy()
    bands_algo = es.FrequencyBands(frequencyBands=octave_edges_hz(), sampleRate=float(sample_rate))

    centroids: list[float] = []
    spreads: list[float] = []
    skews: list[float] = []
    kurts: list[float] = []
    entropies: list[float] = []
    roll_85: list[float] = []
    roll_95: list[float] = []
    band_rows: list[np.ndarray] = []

    signal = np.ascontiguousarray(mid, dtype=np.float32)
    for frame in es.FrameGenerator(signal, frameSize=frame_size, hopSize=hop, startFromZero=True):
        frame = np.asarray(frame, dtype=np.float32)
        if float(np.sqrt(np.mean(frame * frame))) < 1e-5:
            continue
        spec = spectrum(window(frame))
        spec = np.asarray(spec, dtype=np.float32)
        if not np.any(spec > 0):
            continue
        c = float(centroid(spec))
        spread, skew, kurt = shape(moments_algo(spec))
        centroids.append(c)
        variance = float(spread)
        spreads.append(float(np.sqrt(variance)) if variance >= 0 else float("nan"))
        skews.append(float(skew))
        kurts.append(float(kurt))
        entropies.append(float(entropy(spec)))
        roll_85.append(float(rolloff_85(spec)))
        roll_95.append(float(rolloff_95(spec)))
        band_rows.append(np.asarray(bands_algo(spec), dtype=np.float64))

    def _mean(series: list[float]) -> float:
        if not series:
            return float("nan")
        return float(np.nanmean(np.asarray(series, dtype=np.float64)))

    values = {
        "spectral_centroid_hz": _mean(centroids),
        "spectral_spread_hz": _mean(spreads),
        "spectral_skewness": _mean(skews),
        "spectral_kurtosis": _mean(kurts),
        "spectral_entropy": _mean(entropies),
        "spectral_rolloff_85_hz": _mean(roll_85),
        "spectral_rolloff_95_hz": _mean(roll_95),
    }
    if band_rows:
        mean_power = np.mean(np.vstack(band_rows), axis=0)
        for center, power in zip(OCTAVE_CENTERS_HZ, mean_power):
            values[f"band_db_{center}"] = _safe_db(float(power))
    else:
        for center in OCTAVE_CENTERS_HZ:
            values[f"band_db_{center}"] = float("nan")
    return values


def _spatial(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    energy_l = float(np.sum(left * left))
    energy_r = float(np.sum(right * right))
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    energy_m = float(np.sum(mid * mid))
    energy_s = float(np.sum(side * side))
    values = {
        "lr_balance_db": _ratio_db(energy_r, energy_l),
        "ms_ratio_db": _ratio_db(energy_s, energy_m),
    }

    frame_size = FRAME_SIZE
    hop = HOP_SIZE
    window = es.Windowing(type="hann", size=frame_size, normalized=False)
    spectrum = es.Spectrum(size=frame_size)
    freqs = np.linspace(0.0, sample_rate / 2.0, frame_size // 2 + 1)
    sum_w = 0.0
    sum_wp = 0.0
    sum_wp2 = 0.0
    frac_w = np.zeros(5, dtype=np.float64)
    band_w = np.zeros(len(OCTAVE_CENTERS_HZ), dtype=np.float64)
    band_wp = np.zeros(len(OCTAVE_CENTERS_HZ), dtype=np.float64)
    band_wp2 = np.zeros(len(OCTAVE_CENTERS_HZ), dtype=np.float64)
    edges = octave_edges_hz()
    band_masks = []
    for low, high in zip(edges[:-1], edges[1:]):
        band_masks.append((freqs >= low) & (freqs < high))
    overall_mask = (freqs >= 20.0) & (freqs <= sample_rate / 2.0)

    left_f = np.ascontiguousarray(audio[:, 0], dtype=np.float32)
    right_f = np.ascontiguousarray(audio[:, 1], dtype=np.float32)
    for frame_l, frame_r in zip(
        es.FrameGenerator(left_f, frameSize=frame_size, hopSize=hop, startFromZero=True),
        es.FrameGenerator(right_f, frameSize=frame_size, hopSize=hop, startFromZero=True),
    ):
        spec_l = np.asarray(spectrum(window(np.asarray(frame_l, dtype=np.float32))), dtype=np.float64)
        spec_r = np.asarray(spectrum(window(np.asarray(frame_r, dtype=np.float32))), dtype=np.float64)
        power_l = spec_l ** 2
        power_r = spec_r ** 2
        weight = power_l + power_r
        pan = np.zeros_like(weight)
        usable = weight > 1e-12
        pan[usable] = (power_r[usable] - power_l[usable]) / weight[usable]

        w = weight[overall_mask]
        p = pan[overall_mask]
        sum_w += float(np.sum(w))
        sum_wp += float(np.sum(w * p))
        sum_wp2 += float(np.sum(w * p * p))
        for index in range(5):
            low, high = PAN_EDGES[index], PAN_EDGES[index + 1]
            if index == 4:
                chosen = (p >= low) & (p <= high + 1e-9)
            else:
                chosen = (p >= low) & (p < high)
            frac_w[index] += float(np.sum(w[chosen]))
        for band_index, mask in enumerate(band_masks):
            wb = weight[mask]
            pb = pan[mask]
            band_w[band_index] += float(np.sum(wb))
            band_wp[band_index] += float(np.sum(wb * pb))
            band_wp2[band_index] += float(np.sum(wb * pb * pb))

    if sum_w > 0:
        centroid = sum_wp / sum_w
        spread = float(np.sqrt(max(sum_wp2 / sum_w - centroid * centroid, 0.0)))
        values["panning_centroid"] = float(centroid)
        values["panning_spread"] = spread
        for name, weight in zip(PAN_FRACTION_NAMES, frac_w):
            values[name] = float(weight / sum_w)
    else:
        values["panning_centroid"] = float("nan")
        values["panning_spread"] = float("nan")
        for name in PAN_FRACTION_NAMES:
            values[name] = float("nan")

    for band_index, center in enumerate(OCTAVE_CENTERS_HZ):
        if band_w[band_index] > 0:
            centroid = band_wp[band_index] / band_w[band_index]
            second = band_wp2[band_index] / band_w[band_index]
            values[f"panning_centroid_{center}"] = float(centroid)
            values[f"panning_spread_{center}"] = float(np.sqrt(max(second - centroid * centroid, 0.0)))
        else:
            values[f"panning_centroid_{center}"] = float("nan")
            values[f"panning_spread_{center}"] = float("nan")
    return values


def measure_matched(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, float]:
    """Measure one stereo buffer that is already at the analysis sample rate."""
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    mid = np.ascontiguousarray(((left + right) * 0.5).astype(np.float32), dtype=np.float32)

    _integrated, loudness_range, momentary = integrated_loudness(audio, sample_rate)
    finite_momentary = momentary[np.isfinite(momentary)]
    momentary_std = float(np.std(finite_momentary)) if len(finite_momentary) else float("nan")
    crest_100 = np.nanmean([_crest_db(left, int(0.1 * sample_rate)), _crest_db(right, int(0.1 * sample_rate))])
    crest_1s = np.nanmean([_crest_db(left, int(1.0 * sample_rate)), _crest_db(right, int(1.0 * sample_rate))])
    amp_centroid, amp_spread, amp_skew, amp_kurt = _amplitude_shape(mid)

    values = _spectral_and_bands(mid, sample_rate)
    values.update(
        {
            "crest_factor_100ms_db": float(crest_100),
            "crest_factor_1s_db": float(crest_1s),
            "lra_lu": float(loudness_range),
            "momentary_loudness_std_lu": momentary_std,
            "amplitude_centroid": amp_centroid,
            "amplitude_spread": amp_spread,
            "amplitude_skewness": amp_skew,
            "amplitude_kurtosis": amp_kurt,
        }
    )
    values.update(_spatial(audio, sample_rate))
    for name in outcome_column_names():
        values.setdefault(name, float("nan"))
    return values


def analyze_file(path: str, gain_db: float) -> TrackFeatures:
    audio, source_rate, channels, warnings = load_stereo(path)
    audio = resample_stereo(audio, source_rate, SAMPLE_RATE)
    duration = float(len(audio) / SAMPLE_RATE) if len(audio) else 0.0
    loudness_before, _lra_before, _momentary = integrated_loudness(audio, SAMPLE_RATE)
    if not np.isfinite(loudness_before):
        warnings.append("Integrated loudness could not be measured. No gain was applied.")
        gain_db = 0.0
    matched = apply_gain_db(audio, gain_db)
    peak = float(np.max(np.abs(matched))) if len(matched) else 0.0
    if peak > 1.0:
        warnings.append(
            f"After gain, the peak is {peak:.2f} (full scale is 1). Samples were not limited or clipped."
        )
    loudness_after, _lra_after, _momentary_after = integrated_loudness(matched, SAMPLE_RATE)
    values = measure_matched(matched, SAMPLE_RATE)
    return TrackFeatures(
        source_sample_rate_hz=source_rate,
        channel_count=channels,
        duration_s=duration,
        integrated_loudness_lufs_before=float(loudness_before),
        applied_gain_db=float(gain_db),
        integrated_loudness_lufs_after=float(loudness_after),
        values=values,
        warnings=warnings,
    )


def measure_loudness(path: str) -> tuple[float, float]:
    """Return integrated loudness in LUFS and duration in seconds at 48 kHz."""
    audio, source_rate, _channels, _warnings = load_stereo(path)
    audio = resample_stereo(audio, source_rate, SAMPLE_RATE)
    loudness, _lra, _momentary = integrated_loudness(audio, SAMPLE_RATE)
    duration = float(len(audio) / SAMPLE_RATE) if len(audio) else 0.0
    return float(loudness), duration
