"""Paired exploratory resting EEG alpha analysis of an open public dataset.

No identifying or clinical data are written to the output. EDF inputs stay local.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import signal

from download import BASE, SAMPLE, RUNS, paths, verify_checksums

CHANNELS = ("O1", "OZ", "O2")
FS = 160
START, END = 5, 55
WINDOW, STEP = 4, 2
MIN_WINDOWS = 15
MIN_PTP, MAX_PTP = 1, 200
ALPHA = (8, 13)
TOTAL = (1, 40)
BOOTSTRAP_SEED = 2027
BOOTSTRAP_SAMPLES = 10000
ATTRIBUTION = {
    "source": "Schalk, G. (2009). EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet.",
    "doi": "https://doi.org/10.13026/C28G6P",
    "license": "Open Data Commons Attribution License 1.0",
    "license_url": "https://physionet.org/content/eegmmidb/view-license/1.0.0/",
    "source_page": "https://physionet.org/content/eegmmidb/1.0.0/",
}


@dataclass(frozen=True)
class EDFRecording:
    fs: int
    seconds: float
    signals_uv: dict[str, np.ndarray]


def read_edf(path: Path, channel_names=CHANNELS) -> EDFRecording:
    """Read regular continuous 16-bit EDF records; no EDF+D or resampling.

    Parse only necessary fields (not patient ID, recording ID, date or time).
    Validate file size, dimensions and units, and apply physical calibration.
    This small reader is for this dataset; it is not a general clinical reader.
    """
    raw = path.read_bytes()
    if len(raw) < 256 or not raw.startswith(b"0       "):
        raise ValueError(f"Not an EDF version 0 record: {path.name}")
    header = raw[:256]
    hbytes = int(header[184:192])
    reserved = header[192:236].decode("ascii").strip()
    records = int(header[236:244])
    duration = float(header[244:252])
    ns = int(header[252:256])
    if reserved.startswith("EDF+D") or records <= 0 or duration <= 0 or ns <= 0:
        raise ValueError("Only regular continuous records are supported")
    if hbytes != 256 * (ns + 1) or hbytes >= len(raw):
        raise ValueError("Unexpected EDF header")
    fields = {}
    offset = 256
    for name, size in (("label",16), ("transducer",80), ("unit",8),
                       ("pmin",8), ("pmax",8), ("dmin",8), ("dmax",8),
                       ("prefilter",80), ("samples",8), ("reserved",32)):
        fields[name] = [
            raw[offset+i*size:offset+(i+1)*size].decode("ascii").strip()
            for i in range(ns)]
        offset += ns * size
    labels = [label.rstrip(". ").upper() for label in fields["label"]]
    samples = np.array([int(v) for v in fields["samples"]])
    if np.any(samples <= 0):
        raise ValueError("Invalid EDF record sample count")
    record_width = int(samples.sum())
    if len(raw) != hbytes + records * record_width * 2:
        raise ValueError("Truncated or unexpected EDF data size")
    digital = np.frombuffer(raw, dtype="<i2", offset=hbytes).reshape(records, record_width)
    result = {}
    sample_offsets = np.r_[0, np.cumsum(samples)]
    rate = None
    for name in channel_names:
        if labels.count(name) != 1:
            raise ValueError(f"Missing or duplicate requested signal {name}")
        index = labels.index(name)
        if fields["unit"][index] not in ("uV", "µV", "μV"):
            raise ValueError(f"Unsupported physical unit on {name}")
        fs = samples[index] / duration
        if fs != FS or (rate is not None and rate != fs):
            raise ValueError(f"Unexpected sampling rate on {name}: {fs}")
        rate = fs
        pmin, pmax, dmin, dmax = [float(fields[k][index]) for k in ("pmin", "pmax", "dmin", "dmax")]
        if not (np.isfinite([pmin,pmax,dmin,dmax]).all() and pmax > pmin and dmax > dmin):
            raise ValueError("Invalid physical calibration")
        values = digital[:,sample_offsets[index]:sample_offsets[index+1]].reshape(-1)
        if np.any((values < dmin) | (values > dmax)):
            raise ValueError("Digital sample outside indicated limits")
        result[name] = pmin + (values.astype(float)-dmin) * (pmax-pmin)/(dmax-dmin)
    if records * duration < END:
        raise ValueError("EDF record too short for the fixed analysis interval")
    return EDFRecording(int(rate), records * duration, result)


def windows(x: np.ndarray, fs: int) -> np.ndarray:
    if fs != FS or x.ndim != 1 or len(x) < END*fs:
        raise ValueError("Expected a continuous 160 Hz signal of at least 55s")
    x = x[START*fs:END*fs]
    n, hop = WINDOW*fs, STEP*fs
    return np.stack([x[i:i+n] for i in range(0,len(x)-n+1,hop)])


def clean_mask(w: np.ndarray) -> np.ndarray:
    finite = np.isfinite(w).all(axis=1)
    ptp = np.ptp(w, axis=1)
    return finite & (ptp >= MIN_PTP) & (ptp <= MAX_PTP)


def psd_for_windows(w: np.ndarray, fs: int):
    """Mean one-sided Hann-window periodogram density = Welch estimator."""
    if not len(w):
        raise ValueError("No windows")
    f, psd = signal.periodogram(w, fs=fs, window="hann", detrend="constant",
                               scaling="density", axis=1)
    return f, psd.mean(axis=0)


def bandpower(f, psd, band):
    mask = (f >= band[0]) & (f <= band[1])
    if mask.sum() < 2:
        raise ValueError("Frequency grid insufficient")
    return float(np.trapezoid(psd[mask], f[mask]))


def power_for_recording(recording: EDFRecording, reject: bool):
    alpha, total, valid_counts = [], [], []
    for name in CHANNELS:
        w = windows(recording.signals_uv[name], recording.fs)
        mask = clean_mask(w) if reject else np.isfinite(w).all(axis=1)
        valid_counts.append(int(mask.sum()))
        if mask.sum() < (MIN_WINDOWS if reject else 1):
            continue
        f, psd = psd_for_windows(w[mask], recording.fs)
        alpha.append(bandpower(f, psd, ALPHA))
        total.append(bandpower(f, psd, TOTAL))
    if len(alpha) != len(CHANNELS) or min(alpha) <= 0 or min(total) <= 0:
        return None, valid_counts
    a, broad = float(np.mean(alpha)), float(np.mean(total))
    return (a, a/broad), valid_counts


def summarize(pairs):
    if len(pairs) < 2:
        return {"included_pairs":len(pairs), "message":"Too few complete pairs for summary"}
    # Pairs are subjects, not channels or overlapping windows.
    a = np.asarray(pairs)
    eo, ec = a[:,0,0], a[:,1,0]
    rel_eo, rel_ec = a[:,0,1], a[:,1,1]
    db = 10*np.log10(ec/eo)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = rng.choice(db, size=(BOOTSTRAP_SAMPLES,len(db)), replace=True).mean(axis=1)
    return {
        "included_pairs":len(pairs),
        "median_eo_alpha_uv2":float(np.median(eo)),
        "median_ec_alpha_uv2":float(np.median(ec)),
        "mean_paired_db_ec_over_eo":float(db.mean()),
        "median_paired_db_ec_over_eo":float(np.median(db)),
        "paired_db_bootstrap95_percentile":[float(x) for x in np.quantile(bootstrap,[.025,.975])],
        "geometric_mean_power_ratio_ec_over_eo":float(10**(db.mean()/10)),
        "pairs_ec_greater_than_eo":int(np.sum(db>0)),
        "median_eo_relative_alpha":float(np.median(rel_eo)),
        "median_ec_relative_alpha":float(np.median(rel_ec)),
        "mean_paired_relative_alpha_change_percentage_points":float(100*np.mean(rel_ec-rel_eo)),
    }


def render_svg(path: Path, result: dict):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="490" viewBox="0 0 900 490">',
             '<title>Resting occipital EEG alpha: exploratory public-data analysis</title>',
             '<desc>Two panels summarize medians of absolute alpha power and mean paired dB contrast. Only aggregate data are plotted.</desc>',
             '<rect width="900" height="490" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#182b43">',
             '<text x="34" y="36" font-size="23" font-weight="bold">Resting occipital EEG alpha power</text>',
             '<text x="34" y="59" font-size="13">Eyes open vs eyes closed · Matched records · O1, Oz, O2 · Exploratory analysis</text>']
    s = result["primary"]
    if s["included_pairs"] < 2:
        parts += ['<text x="34" y="115">Insufficient pairs after quality screening.</text>']
    else:
        parts += ['<text x="55" y="99" font-size="15" font-weight="bold">A  ·  Group medians (µV²)</text>',
                  '<text x="515" y="99" font-size="15" font-weight="bold">B  ·  Paired contrast (dB)</text>']
        maxval = max(s["median_eo_alpha_uv2"], s["median_ec_alpha_uv2"])*1.22
        ytop, ybottom = 130, 355
        dy = ybottom-ytop
        for i in range(5):
            y = ybottom-i*dy/4
            parts += [f'<line x1="91" x2="410" y1="{y}" y2="{y}" stroke="#d5dee5"/>',
                      f'<text x="82" y="{y+4}" font-size="11" text-anchor="end">{maxval*i/4:.1f}</text>']
        for x, key, label, color in ((156,"median_eo_alpha_uv2","Eyes open","#0072b2"),(270,"median_ec_alpha_uv2","Eyes closed","#d55e00")):
            v=s[key]; ht=dy*v/maxval
            parts += [f'<rect x="{x}" y="{ybottom-ht}" width="75" height="{ht}" fill="{color}" rx="2"/>',
                      f'<text x="{x+37.5}" y="{ybottom-ht-8}" font-size="13" text-anchor="middle">{v:.2f}</text>',
                      f'<text x="{x+37.5}" y="378" font-size="12" text-anchor="middle">{label}</text>']
        lo,hi=s["paired_db_bootstrap95_percentile"]; m=s["mean_paired_db_ec_over_eo"]
        l,u=min(lo,0,m)-1,max(hi,0,m)+1
        def x(v): return 530+(v-l)/(u-l)*310
        parts += [f'<line x1="{x(0)}" x2="{x(0)}" y1="130" y2="345" stroke="#657589" stroke-dasharray="5,5"/>',
                  f'<line x1="{x(lo)}" x2="{x(hi)}" y1="232" y2="232" stroke="#0072b2" stroke-width="4"/>',
                  f'<line x1="{x(lo)}" x2="{x(lo)}" y1="222" y2="242" stroke="#0072b2" stroke-width="2"/>',
                  f'<line x1="{x(hi)}" x2="{x(hi)}" y1="222" y2="242" stroke="#0072b2" stroke-width="2"/>',
                  f'<circle cx="{x(m)}" cy="232" r="7" fill="#d55e00"/>',
                  f'<text x="685" y="180" font-size="19" font-weight="bold" text-anchor="middle">{m:+.2f} dB</text>',
                  f'<text x="685" y="197" font-size="12" text-anchor="middle">95% paired bootstrap interval {lo:+.2f} to {hi:+.2f}</text>',
                  f'<text x="{x(0)}" y="364" font-size="11" text-anchor="middle">0</text>',
                  f'<text x="685" y="390" font-size="13" text-anchor="middle">{s["pairs_ec_greater_than_eo"]}/{s["included_pairs"]} included pairs: higher alpha with EC</text>',
                  f'<text x="43" y="413" font-size="12">n = {s["included_pairs"]} of 10 subject pairs after quality screening; group medians are not paired contrasts.</text>']
    parts += ['<text x="34" y="447" font-size="11">Source: Schalk (2009), EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet · DOI 10.13026/C28G6P</text>',
              '<a href="https://physionet.org/content/eegmmidb/view-license/1.0.0/"><text x="34" y="465" font-size="11" fill="#0072b2">Data licensed under ODC-BY 1.0 · https://physionet.org/content/eegmmidb/view-license/1.0.0/</text></a>',
              '</g></svg>']
    path.write_text("\n".join(parts)+"\n",encoding="utf-8")


def run(data: Path, out: Path) -> dict:
    raw_paths = paths()
    # Require all declared inputs: never replace missing subject with another.
    for rel in raw_paths:
        if not (data/rel).is_file():
            raise FileNotFoundError(f"Missing predeclared record {rel}; run download.py")
    official_checksum_list_sha256 = verify_checksums(data)
    clean_pairs, all_pairs = [], []
    same_pairs_unfiltered, excluded_pairs_unfiltered = [], []
    total_windows = kept_windows = 0
    by_condition = {k:{'kept':0,'total':0} for k in ('eyes_open','eyes_closed')}
    durations, rates = [], []
    # Keep exact source locators/checksums in local, excluded provenance manifest only.
    manifest = []
    for subject in SAMPLE:
        clean, unfiltered = [], []
        for run_id in RUNS:
            label=f"S{subject:03d}/S{subject:03d}R{run_id:02d}.edf"
            file=data/label
            record_entry={"url":BASE+label,"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),"bytes":file.stat().st_size}
            manifest.append(record_entry)
            rec=read_edf(file)
            rates.append(rec.fs)
            durations.append(rec.seconds)
            c, valid = power_for_recording(rec, True)
            u, _ = power_for_recording(rec, False)
            kept_windows+=sum(valid)
            run_windows=len(CHANNELS)*len(windows(rec.signals_uv[CHANNELS[0]],rec.fs))
            total_windows+=run_windows
            condition='eyes_open' if run_id==1 else 'eyes_closed'
            by_condition[condition]['kept']+=sum(valid)
            by_condition[condition]['total']+=run_windows
            record_entry['quality_screen']={}
            for channel in CHANNELS:
                w=windows(rec.signals_uv[channel],rec.fs)
                finite=np.isfinite(w).all(axis=1)
                ptp=np.ptp(w,axis=1)
                record_entry['quality_screen'][channel]={
                    'retained':int(clean_mask(w).sum()),
                    'rejected_nonfinite':int((~finite).sum()),
                    'rejected_flat':int((finite & (ptp<MIN_PTP)).sum()),
                    'rejected_high_amplitude':int((finite & (ptp>MAX_PTP)).sum()),
                    'total':len(w)}
            clean.append(c); unfiltered.append(u)
        if all(x is not None for x in clean):
            clean_pairs.append(clean)
            if all(x is not None for x in unfiltered): same_pairs_unfiltered.append(unfiltered)
        elif all(x is not None for x in unfiltered):
            excluded_pairs_unfiltered.append(unfiltered)
        if all(x is not None for x in unfiltered): all_pairs.append(unfiltered)
    result={
        "attribution":ATTRIBUTION,
        "design":{"predeclared_pairs":len(SAMPLE),"records":len(raw_paths),"official_checksum_list_sha256":official_checksum_list_sha256,"official_EDF_checksum_matches":len(raw_paths),"condition_order":["eyes open","eyes closed"],
                  "channels":list(CHANNELS),"fs_hz":FS,"observed_record_duration_range_s":[min(durations),max(durations)],
                  "interval_s":[START,END],"window_s":WINDOW,"overlap_s":WINDOW-STEP,
                  "window":"periodic Hann","detrend":"constant","fft_resolution_hz":1/WINDOW,
                  "alpha_band_hz":list(ALPHA),"relative_denominator_hz":list(TOTAL),
                  "artifact_screen":{"ptp_uv_inclusive":[MIN_PTP,MAX_PTP],"min_windows_each_channel_each_run":MIN_WINDOWS,
                                     "kept_channel_windows":kept_windows,"total_channel_windows":total_windows,
                                     "counts_by_condition":by_condition},
                  "bootstrap_seed":BOOTSTRAP_SEED,"bootstrap_draws":BOOTSTRAP_SAMPLES,
                  "software":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__}},
        "primary":summarize(clean_pairs),
        "sensitivity_unscreened":summarize(all_pairs),
        "posthoc_unscreened_same_primary_subset":summarize(same_pairs_unfiltered),
        "posthoc_unscreened_excluded_subset":summarize(excluded_pairs_unfiltered),
    }
    out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    (data/"private_source_manifest.json").write_text(json.dumps({"attribution":ATTRIBUTION,"official_checksum_list_sha256":official_checksum_list_sha256,"records":manifest},indent=2)+"\n",encoding="utf-8")
    render_svg(out/"alpha_summary.svg",result)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    opts=parser.parse_args()
    result=run(opts.data,opts.out)
    print(json.dumps(result,indent=2))
