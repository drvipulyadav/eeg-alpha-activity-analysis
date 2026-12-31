# Resting occipital EEG alpha: eyes open versus eyes closed

**A reproducible computational neuroscience portfolio | Secondary analysis of real open EEG data**

Does posterior alpha-band power change when the eyes are closed? This exploratory paired reanalysis uses public resting-state EEG recordings from the PhysioNet EEG Motor Movement/Imagery Dataset. It neither collects new participant data nor constitutes a diagnostic tool, clinical study, brain-source model, or novel biological discovery.

![Aggregate alpha-power medians and paired contrast, four of ten pairs retained](results/alpha_summary.svg)

Figure: original aggregate analysis using **Schalk (2009), EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet** ([data DOI](https://doi.org/10.13026/C28G6P), [ODC-BY 1.0 data license](https://physionet.org/content/eegmmidb/view-license/1.0.0/)). The primary screened result contains only four of ten available pairs.

## Data and question

The source archive describes 64-channel scalp EEG sampled at 160 Hz. The first two runs are one-minute resting baselines: eyes open (run 01) followed by eyes closed (run 02). We selected the first ten consecutively numbered subjects before inspecting outcomes, using both conditions for each subject. No replacement occurred. Twenty actual EDF recordings were retrieved; all 20 matched the official published SHA256 checksum list, and all selected signals were 160 Hz with 61 seconds recorded. The primary and sensitivity analyses use the same fixed 50-second interval (seconds 5–55) in both runs.

We expected higher posterior alpha during eyes closed, a known physiological pattern. Van de Steen et al. (2022) previously investigated this contrast with the same source dataset. This small educational reanalysis is not a replication of their dynamic causal modelling, and does not estimate inhibitory connectivity or underlying sources.

## Analysis

1. Read the continuous 16-bit EDF records, validating header, length, sampling rate, calibration and unique normalized channel names. The reader only extracts required fields and the O1, Oz and O2 channels in µV (never identifiers, record dates or annotations), and does not support discontinuous EDF or arbitrary clinical files. It is tested with synthetic files; no independent MNE/PyEDFlib file-parser cross-check was performed.
2. Crop the fixed interval from 5 seconds inclusive to 55 seconds exclusive. Divide each channel into 24 overlapping four-second windows, with a two-second hop, periodic Hann window, constant detrending and 0.25 Hz FFT spacing.
3. **Primary quality screen:** before checking group outcomes, set inclusive peak-to-peak range 1–200 µV, require finite values and at least 15 of 24 retained windows in every target channel in both runs. Otherwise exclude the subject pair rather than filling or substituting data. This simple screen catches flat/extreme-amplitude windows, but cannot isolate physiological alpha from all artifacts. No adaptive thresholding, ICA, re-referencing, interpolation or other artifact correction is applied.
4. Compute mean one-sided window periodogram power spectral density (Welch-equivalent estimate on the retained Hann windows). Integrate 8–13 Hz (inclusive endpoints, trapezoidal integration) per channel in µV². Average the **three channel powers**, not the voltages. Compute relative alpha power as the average alpha power divided by the average 1–40 Hz power.
5. For each included person, obtain paired contrast in decibels: `10 × log10(P_closed / P_open)`. Report mean and median across subject pairs, fraction with higher alpha during eyes closed, and the geometric mean power ratio. Percentile bootstrap (10,000 resamples, fixed seed 2027) resamples the **subject-pair dB values** as whole units, not channels or overlapping windows. No significance test is claimed.
6. Sensitivity: repeat with all finite windows and no amplitude screen, retaining the same ten initially declared pairs. After observing exclusions, add two transparency checks: unscreened results limited to the four primary retained pairs, and unscreened results for the six excluded pairs. These two checks are explicitly **post hoc**, do not tune thresholds, and are not confirmatory.

## Quality control and findings

The fixed screen retained 656/1,440 channel-windows (45.6%): 370/720 EO (51.4%) and 286/720 EC (39.7%). Windows overlap, so these counts are not independent epochs or total unique duration. Each channel had 50 seconds before screening; retained window counts, not disjoint retained time, define inclusion. Only 4/10 complete subject pairs met the minimum in all three channels both times; 6 were excluded. The major attrition is a substantive limitation.

| Analysis | Pairs | Mean paired EC/EO dB | Geometric mean EC/EO power ratio | Higher EC |
|---|---:|---:|---:|---:|
| Primary, screened | 4 | +6.04 dB | 4.02× | 4/4 |
| Unscreened sensitivity, all pairs | 10 | +7.73 dB | 5.94× | 10/10 |
| Post hoc, unscreened same four primary pairs | 4 | +5.95 dB | 3.93× | 4/4 |
| Post hoc, unscreened six excluded pairs | 6 | +8.93 dB | 7.81× | 6/6 |

Primary medians: eyes open 22.52 µV²; eyes closed 133.82 µV². Mean paired dB is +6.04, with an indicative 95% bootstrap interval of +1.29 to +10.89 dB. The group medians should not be divided to estimate the paired ratio. Median relative alpha is 12.66% EO and 33.17% EC; mean paired relative-alpha difference is +25.23 percentage points. The bootstrap interval is fragile at n=4 and does not account for selection from the original sample.

Directionally, the aggregate results agree with the expected phenomenon in these data. The amplitude screen retained fewer windows with closed eyes; it could remove high-amplitude physiological alpha along with artifacts. The post hoc subgroup comparisons suggest sample selection contributes to the difference between primary and all-pair estimates. This does not validate the screen or establish an unbiased population effect. The unscreened result can include artifacts. Threshold changes would need to be preplanned for a separate analysis.

## Reproduce

Tested with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python download.py --data data
python analysis.py --data data --out results
```

The download command retrieves only 20 source EDFs (~25.5 MB total) and the official checksum list, and verifies all EDF hashes against that list. The analysis verifies them again and does not replace missing or mismatched recordings. After download the analysis works offline. The exact SHA256 of the official checksum-list file used in this run is `7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208`.

Outputs:

- `results/results.json`: aggregate estimates, software versions, all method settings, quality counts and license attribution.
- `results/alpha_summary.svg`: original aggregate figure (open in a browser).
- `data/private_source_manifest.json`: local-only exact source URLs/digests and per-record/channel quality counts; do not publish or commit. The `data/` directory, EDF files and this manifest are excluded from this project package and ignored by Git. No individual EEG or subject-specific power values are written to public-ready results.
- `test_analysis.py`: eight synthetic tests including calibrated EDF reads with reordered labels, truncated/missing-channel rejection, known sine-wave alpha power, Welch equivalence, known fourfold paired ratio, flat/extreme-amplitude quality screening, insufficient windows and pair-count guards. Synthetic fixtures test computation only; real-source results come from the downloaded recordings.

The full paired analysis was rerun twice using the same verified inputs and software: the aggregate JSON and SVG outputs matched byte-for-byte. No dependency or API fees were required for the analysis.

## Limits and ethics

- Convenience subset of ten consecutively numbered public recordings; only four included in the primary analysis. It is not a representative population sample. Overlapping windows and electrodes are technical observations, not independent participants.
- EO always comes before EC, so condition is confounded with order and elapsed time. Eye movements, facial/muscle activity, vigilance, electrode reference and recording artifacts may influence the contrast.
- Fixed alpha band, simple artifact screen and three scalp channels provide a descriptive spectral measure, not individualized alpha peak estimation or localized cortical activity.
- No diagnosis, classification of disease, consciousness inference or inference about sleep, cognitive ability, or neural mechanisms is made. No new animal or human experiments were conducted, and no participant was contacted or identified.
- The raw EEG files stay local; no per-subject measurements or individual signal traces are included in the public-ready package. The source database license is separate from software licensing and does not waive privacy rights.

## Sources and acknowledgement

- Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset*, v1.0.0. PhysioNet. RRID:SCR_007345. [DOI](https://doi.org/10.13026/C28G6P) · [Source page](https://physionet.org/content/eegmmidb/1.0.0/) · [Data license: Open Data Commons Attribution License 1.0](https://physionet.org/content/eegmmidb/view-license/1.0.0/). The results and original figure contain an analysis of data released under that license.
- Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR (2004). *BCI2000: A general-purpose brain-computer interface system.* IEEE Transactions on Biomedical Engineering 51(6), 1034–1043. [PubMed 15188875](https://pubmed.ncbi.nlm.nih.gov/15188875/).
- Pollard T et al. (2026). *PhysioNet as a global platform for biomedical research.* Nature Health 1, 792–795. [DOI](https://doi.org/10.1038/s44360-026-00096-z).
- Van de Steen F et al. (2022). *Dynamic causal modelling shows a prominent role of local inhibition in alpha power modulation in higher visual cortex.* PLoS Computational Biology 18(12), e1009988. [DOI](https://doi.org/10.1371/journal.pcbi.1009988). Scientific background for the EO/EC contrast; this portfolio does not repeat their connectivity modelling.

## Provenance

Prepared as a review-ready neuroscience portfolio project for Vipul Yadav. ChatGPT generated the implementation, tests, analysis, figure and documentation; AI assistance is explicitly disclosed. The public dataset is credited to its original creators. This is a secondary educational analysis, not a peer-reviewed publication or a claim of independently collected data. The portfolio owner should review the code, understand the quality-screening limitation and reproduce the analysis before publishing or citing it in an application.
