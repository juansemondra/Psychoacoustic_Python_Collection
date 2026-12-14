"""One figure per measured variable, plus a deviation overview."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from psychoacoustics.features import outcome_column_names

CONDITION_COLORS = {
    "sum": "#1f1f1f",
    "no_ref": "#0072B2",
    "with_ref": "#E69F00",
    "practice": "#009E73",
    "other": "#7A7A7A",
}

CONDITION_LABELS = {
    "sum": "Unprocessed sum",
    "no_ref": "Mix, no reference",
    "with_ref": "Mix, with reference",
    "practice": "Practice",
    "other": "Other",
}


def _finite(rows: list[dict[str, object]], key: str, condition: str | None = None) -> list[float]:
    values = []
    for row in rows:
        if condition is not None and row["condition"] != condition:
            continue
        value = float(row[key])
        if np.isfinite(value):
            values.append(value)
    return values


def write_figures(rows: list[dict[str, object]], figure_dir: Path) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in outcome_column_names():
        path = figure_dir / f"{name}.png"
        _plot_variable(rows, name, path, deviation=False)
        written.append(path)
        dev_path = figure_dir / f"{name}__dev.png"
        _plot_variable(rows, f"{name}__dev", dev_path, deviation=True)
        written.append(dev_path)
    overview = figure_dir / "00_deviation_overview.png"
    _plot_overview(rows, overview)
    written.insert(0, overview)
    return written


def _plot_variable(rows: list[dict[str, object]], key: str, path: Path, deviation: bool) -> None:
    conditions = []
    for row in rows:
        if deviation and row["is_baseline"]:
            continue
        if row["condition"] not in conditions:
            conditions.append(str(row["condition"]))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=120)
    plotted = False
    for index, condition in enumerate(conditions):
        values = _finite(rows, key, condition)
        if not values:
            continue
        plotted = True
        jitter = (np.arange(len(values)) - (len(values) - 1) / 2.0) * 0.04
        x = np.full(len(values), index, dtype=float) + jitter
        ax.scatter(
            x,
            values,
            s=46,
            color=CONDITION_COLORS.get(condition, "#444444"),
            zorder=3,
            label=CONDITION_LABELS.get(condition, condition),
        )
        ax.hlines(float(np.mean(values)), index - 0.18, index + 0.18, colors="#111111", linewidth=1.4, zorder=2)
    if deviation:
        ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS.get(item, item) for item in conditions], rotation=15, ha="right")
    title = key.replace("__dev", " — deviation from the unprocessed sum").replace("_", " ")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("Deviation from the sum" if deviation else "Value")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not plotted:
        ax.text(0.5, 0.5, "No finite values", transform=ax.transAxes, ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_overview(rows: list[dict[str, object]], path: Path) -> None:
    variables = [
        "spectral_centroid_hz",
        "spectral_spread_hz",
        "spectral_rolloff_85_hz",
        "crest_factor_100ms_db",
        "crest_factor_1s_db",
        "lra_lu",
        "band_db_63",
        "band_db_125",
        "band_db_250",
        "band_db_500",
        "band_db_1000",
        "band_db_2000",
        "band_db_4000",
        "band_db_8000",
        "band_db_16000",
        "lr_balance_db",
        "ms_ratio_db",
        "panning_centroid",
    ]
    mix_rows = [row for row in rows if not row["is_baseline"]]
    fig, ax = plt.subplots(figsize=(11.5, max(3.2, 0.38 * max(len(mix_rows), 1) + 1.6)), dpi=120)
    if not mix_rows:
        ax.text(0.5, 0.5, "No mixes to compare with the sum", transform=ax.transAxes, ha="center")
        fig.savefig(path)
        plt.close(fig)
        return
    matrix = []
    labels = []
    for row in mix_rows:
        matrix.append([float(row[f"{name}__dev"]) for name in variables])
        labels.append(str(row["filename"]))
    data = np.asarray(matrix, dtype=np.float64)
    finite = data[np.isfinite(data)]
    limit = float(np.nanpercentile(np.abs(finite), 95)) if finite.size else 1.0
    limit = max(limit, 1e-6)
    image = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels([item.replace("_", "\n") for item in variables], fontsize=7)
    ax.set_title("Deviation from the unprocessed sum", loc="left")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Mix minus sum")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
