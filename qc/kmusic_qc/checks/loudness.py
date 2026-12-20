"""클리핑 및 음량."""
from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly

from ..audio import Audio, runs
from ..verdict import CheckResult


def true_peak_dbtp(y: np.ndarray, oversample: int = 4) -> float:
    """ITU-R BS.1770 방식에 가까운 4배 오버샘플링 트루피크."""
    up = resample_poly(y, oversample, 1, axis=-1)
    return float(20 * np.log10(max(np.abs(up).max(), 1e-12)))


def short_term_loudness(y: np.ndarray, sr: int, win: float = 3.0, hop: float = 1.0) -> np.ndarray:
    meter = pyln.Meter(sr, block_size=0.4)
    n, h = int(win * sr), int(hop * sr)
    vals = []
    for s in range(0, max(1, y.shape[1] - n + 1), h):
        seg = y[:, s:s + n].T
        try:
            vals.append(meter.integrated_loudness(seg))
        except ValueError:
            pass
    v = np.array(vals)
    return v[np.isfinite(v)]


def run(audio: Audio, cfg: dict, rules) -> CheckResult:
    r = CheckResult("clipping_loudness", "클리핑 및 음량")
    y, sr = audio.y, audio.sr
    c = cfg["clipping_loudness"]

    peak = float(np.abs(y).max())
    sample_peak_db = 20 * np.log10(max(peak, 1e-12))
    # 클리핑: 풀스케일 근처 값이 연속으로 이어지는 구간 (한 표본이 0dBFS 인 것과 구분)
    clip_level = c["clip_sample_level"]
    clip_runs = 0
    clip_times: list[float] = []
    for ch in y:
        for s, e in runs(np.abs(ch) >= clip_level):
            if e - s >= c["clip_min_run"]:
                clip_runs += 1
                clip_times.append(s / sr)
    tp = true_peak_dbtp(y)

    meter = pyln.Meter(sr)
    integrated = float(meter.integrated_loudness(y.T))
    st = short_term_loudness(y, sr)
    lra = float(np.percentile(st, 95) - np.percentile(st, 10)) if len(st) > 3 else None
    st_max = float(st.max()) if len(st) else None

    r.metrics = {
        "sample_peak_dbfs": round(sample_peak_db, 2),
        "true_peak_dbtp": round(tp, 2),
        "clipped_runs": clip_runs,
        "integrated_lufs": round(integrated, 2),
        "loudness_range_lu": None if lra is None else round(lra, 2),
        "short_term_max_lufs": None if st_max is None else round(st_max, 2),
        "duration_s": round(audio.duration, 2),
    }
    r.apply(rules["clip_runs_max"], clip_runs)
    r.apply(rules["true_peak_hard_max"], tp)
    r.apply(rules["true_peak_project_max"], tp)
    r.apply(rules["integrated_lufs_max"], integrated)
    r.apply(rules["integrated_lufs_min"], integrated)
    if lra is not None:
        r.apply(rules["lra_max"], lra)
    for t in sorted(set(round(x, 2) for x in clip_times))[:50]:
        r.segments.append({"start": t, "end": t, "reason": "연속 풀스케일 표본(클리핑)"})
    r.summary = (f"통합 {integrated:.1f} LUFS, 트루피크 {tp:.1f} dBTP, "
                 f"클리핑 구간 {clip_runs}개, 음량 범위 {lra if lra is None else round(lra, 1)} LU")
    r.notes.append("트루피크는 4배 오버샘플링 근사치. MP3는 디코딩 후 값이라 WAV와 조금 다를 수 있음.")
    return r
