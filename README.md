# Stereo analyzer

Local tool for the jazz mixing study. It loads finished stereo files, gain-matches every mix to the unprocessed sum, and writes a CSV plus one graph per variable.

This Mac needs Python 3.14 because that is the Essentia wheel available for Apple silicon. A virtual environment is already in `.venv` if you are on the machine where this was set up.

```bash
source .venv/bin/activate
python app.py
```

Then open http://127.0.0.1:8741

The baseline must be the unprocessed sum, tagged **Sum**. Every other file is scaled by one gain so its ITU-R BS.1770 integrated loudness matches that sum. The gain does not limit or clip. If the peak goes past full scale, the file is kept that way and the CSV records a warning.

Integrated loudness is the matching target. It is stored so you can check the match. It is not one of the outcome variables.

## Tags

| Condition | Meaning |
| --- | --- |
| Sum | Unprocessed sum of the multitrack. One of these is the baseline. |
| No reference | Mix made with the faithfulness brief only. |
| With reference | Mix made with the faithfulness brief plus the other song as a spectral target. |
| Practice | A file used to try the tool. Excluded from the study comparison if you leave it out of the later statistics. |
| Other | Anything else. |

Engineer and extra tags are free text. They are copied into the CSV.

## What is measured

All of these are computed after gain matching, on the whole file.

**Spectrum**, mid signal (L+R)/2, mean of Essentia frame measures. Frame length 4096 samples, hop 2048, at 48 kHz:

- `spectral_centroid_hz` — center of mass of the spectrum, Hz
- `spectral_spread_hz` — standard deviation of that spectrum, Hz (square root of the Essentia distribution spread)
- `spectral_skewness`
- `spectral_kurtosis`
- `spectral_entropy` — Essentia Shannon entropy of each magnitude spectrum, averaged
- `spectral_rolloff_85_hz` — frequency under which 85% of the spectral energy sits
- `spectral_rolloff_95_hz` — the same at 95%

**Dynamics**

- `crest_factor_100ms_db` — mean of 20·log10(peak/RMS) over 100 ms windows, averaged across left and right
- `crest_factor_1s_db` — the same over 1 s windows
- `lra_lu` — loudness range, EBU Tech 3342, from Essentia `LoudnessEBUR128`
- `momentary_loudness_std_lu` — standard deviation of K-weighted momentary loudness (400 ms)
- `amplitude_centroid`, `amplitude_spread`, `amplitude_skewness`, `amplitude_kurtosis` — shape of the mid-signal amplitude distribution. Spread is the standard deviation. On files longer than about 2 million samples, the moments use evenly spaced samples.

**Octave-band energy**, dB, IEC bands centered at 63, 125, 250, 500, 1000, 2000, 4000, 8000, and 16000 Hz. Columns are `band_db_63` and so on. Essentia sums power in each band.

**Space**

- `lr_balance_db` — 10·log10(energy right / energy left). Zero is equal. Positive means more energy on the right. A silent side is reported as ±120 dB so the cell stays numeric.
- `ms_ratio_db` — 10·log10(side energy / mid energy)
- `panning_centroid` — energy-weighted mean pan from −1 (left) to +1 (right), from 20 Hz up
- `panning_spread` — energy-weighted standard deviation of that pan
- `pan_energy_frac_hard_left`, `pan_energy_frac_left`, `pan_energy_frac_center`, `pan_energy_frac_right`, `pan_energy_frac_hard_right` — share of spectral energy in five pan regions
- `panning_centroid_63` … `panning_centroid_16000` and `panning_spread_63` … `panning_spread_16000` — the same centroid and spread inside each octave band

Signal-to-noise ratio is not measured. A finished mix has no separate noise track.

Each outcome also has a `__dev` column: the mix minus the unprocessed sum. The baseline row is zero.

## Output

- `features.csv` — one row per file, values and deviations
- `features_long.csv` — one row per file per variable, for later statistics
- `descriptives.csv` — count, mean, standard deviation, and median by condition. No significance tests.
- `figures/` — one PNG of the raw values and one PNG of the deviations for every variable, plus `00_deviation_overview.png`

Files are resampled to 48 kHz before measurement so the 16 kHz band and the loudness meter share one rate.

```bash
python tests/test_features.py
```
